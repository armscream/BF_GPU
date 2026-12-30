// Pins the terrain chunking: a static full-resolution blocked mesh for authored
// worlds that fit (no LOD, no rebuild on camera motion, so nothing can shift under
// WASD), and a camera-distance quadtree with the reference CDLOD distance morph for
// larger worlds. Also covers the shared index template, height sampling, tight
// per-chunk AABBs, view-distance culling and independent per-instance state.

package BF_GPU

import "core:math"
import "core:sync"
import "core:testing"
import "core:time"
import Core "../../Core"
import mth "../../Core/BF_Math"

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



// The shared chunk index template packs every sub-chunk topology largest-first:
// TERRAIN_CHUNK_QUADS, /2 ... 1 quads per axis. Each section must index only its
// own (segments+1)^2 vertex grid; the full grid sits at offset 0.
@(test)
terrain_chunk_index_template :: proc(t: ^testing.T) {
	indices, count := terrain_clip_build_indices(context.allocator)
	defer delete(indices, context.allocator)

	q := int(TERRAIN_CHUNK_QUADS)
	testing.expect_value(t, len(indices), int(TERRAIN_INDEX_CAP))
	testing.expect_value(t, count, u32(q * q * 6))

	offset := 0
	for seg := q; seg >= 1; seg >>= 1 {
		n := seg * seg * 6
		cols := seg + 1
		max_vertex := u32(cols * cols)
		for idx, i in indices[offset:offset + n] {
			testing.expectf(t, idx < max_vertex, "seg %d index %d -> %d >= %d", seg, offset + i, idx, max_vertex)
		}
		offset += n
	}
	testing.expect_value(t, offset, len(indices))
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

// A world that fits the static-uniform ceiling renders as a static step-1 block
// grid: no LOD and no camera-dependent rebuild, so it cannot jerk under WASD.
@(test)
terrain_small_world_is_static :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(128) // <= TERRAIN_UNIFORM_MAX_CELLS
	desc, heights := testclip_desc(cells, 1, testclip_ramp)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")
	terrain_clip_update_at(0, 64, 64, 0)

	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	clip := &TERRAIN_MESHES[0].clip
	testing.expect(t, clip.valid, "terrain valid")
	testing.expect(t, clip.uniform, "small world must use the static uniform path")
	for i in 0 ..< int(clip.chunk_count) {
		testing.expect_value(t, clip.chunks[i].step, u32(1))
	}
	generation := clip.build_generation
	sync.mutex_unlock(&TERRAIN_MESHES[0].lock)

	// Moving the camera must not rebuild the static mesh.
	terrain_clip_update_at(0, 30, 100, 0)
	terrain_clip_update_at(0, 100, 30, 0)

	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	defer sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
	testing.expect_value(t, TERRAIN_MESHES[0].clip.build_generation, generation)
}

// A world larger than the static ceiling runs the real quadtree and coarsens
// with distance: the chunk under the camera is step 1 and far chunks are coarser.
@(test)
terrain_medium_world_uses_quadtree_lod :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(1024) // > TERRAIN_UNIFORM_MAX_CELLS (and large enough to coarsen)
	desc, heights := testclip_desc(cells, 1, testclip_flat)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")
	terrain_clip_update_at(0, 512, 512, 0)

	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	defer sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
	clip := &TERRAIN_MESHES[0].clip
	testing.expect(t, !clip.uniform, "a 1024-cell world must use the quadtree, not the static grid")
	near := testclip_chunk_at(clip, 512, 512)
	if near == nil {
		testing.fail_now(t, "no chunk under the camera")
	}
	testing.expect_value(t, near.step, u32(1))
	max_step := u32(1)
	for i in 0 ..< int(clip.chunk_count) {
		if clip.chunks[i].step > max_step do max_step = clip.chunks[i].step
	}
	testing.expectf(t, max_step > 1, "a 1024-cell world must coarsen far chunks (chunks=%d max_step=%d levels=%d)", clip.chunk_count, max_step, clip.level_count)
}

	// The surface is world-fixed (static weld, no eye morph), so the quadtree leaf
	// set must be stable between cell crossings. Rebuilding on every moving frame
	// only re-walks the tree and re-uploads chunk descriptors, which stutters.
	@(test)
	terrain_quadtree_rebuilds_on_cell_crossing_only :: proc(t: ^testing.T) {
		sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
		defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
		defer terrain_mesh_clear()

		cells := u32(1024)
		desc, heights := testclip_desc(cells, 1, testclip_flat)
		defer delete(heights)
		testing.expect(t, terrain_mesh_set(&desc), "terrain staged")
		terrain_clip_update_at(0, 512, 512, 0)

		sync.mutex_lock(&TERRAIN_MESHES[0].lock)
		gen0 := TERRAIN_MESHES[0].clip.build_generation
		sync.mutex_unlock(&TERRAIN_MESHES[0].lock)

		// Sub-cell camera movement must not rebuild.
		terrain_clip_update_at(0, 512.1, 512.2, 0)
		terrain_clip_update_at(0, 512.4, 511.6, 0)
		sync.mutex_lock(&TERRAIN_MESHES[0].lock)
		testing.expect_value(t, TERRAIN_MESHES[0].clip.build_generation, gen0)
		sync.mutex_unlock(&TERRAIN_MESHES[0].lock)

		// Crossing into the next cell rebuilds.
		terrain_clip_update_at(0, 513.2, 512.2, 0)
		sync.mutex_lock(&TERRAIN_MESHES[0].lock)
		defer sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
		testing.expect(t, TERRAIN_MESHES[0].clip.build_generation > gen0, "cell crossing must rebuild the quadtree")
	}

// A world that does not fit one level block uses the camera-distance quadtree:
// an authored square produces LOD levels at decreasing step.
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
				// Physical slots are ring-shifted; recover the local (unwrapped) index.
				local_x := terrain_ring_index(lx, -int(clip.level_ring_x[l]), width)
				local_z := terrain_ring_index(lz, -int(clip.level_ring_z[l]), width)
				wx := clamp(block_x0 + local_x*step, 0, int(cells))
				wz := clamp(block_z0 + local_z*step, 0, int(cells))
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

// The per-level height store is a ring: a camera-cell crossing advances the ring and
// rewrites only the newly exposed strips. The frame-slot uploader relies on the
// recorded dirty rects to patch a previously synced GPU block; if those rects miss a
// changed slot the GPU block goes stale and the surface shears/shifts under motion.
// This drives real builds across several crossings (small moves, a wrapped strip and
// a jump larger than the window) and reconstructs each block by applying only the
// accumulated dirty rects to the previous physical block, then compares it with the
// freshly built block byte-for-byte.
@(test)
terrain_ring_dirty_strips_reconstruct_block :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(1024)
	desc, heights := testclip_desc(cells, 1, testclip_ramp)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")

	state := &TERRAIN_MESHES[0]
	width := int(TERRAIN_CLIP_WIDTH)
	terrain_clip_update_at(0, 507, 509, 0)

	prev := make([]f32, int(TERRAIN_CLIP_SAMPLES) * int(TERRAIN_CLIP_LEVELS))
	defer delete(prev)
	sim := make([]f32, int(TERRAIN_CLIP_SAMPLES))
	defer delete(sim)
	seen_count: [TERRAIN_CLIP_LEVELS]u64

	sync.mutex_lock(&state.lock)
	level_count := int(state.clip.level_count)
	for l in 0 ..< level_count {
		seen_count[l] = state.dirty_count[l]
		copy(prev[l * int(TERRAIN_CLIP_SAMPLES):], state.clip.blocks[l * int(TERRAIN_CLIP_SAMPLES):])
	}
	sync.mutex_unlock(&state.lock)

	// Register +10, +2 then a wrapped strip, then a jump wider than the window.
	moves := [][2]f32 {
		{508, 509}, {513, 511}, {513, 517}, {900, 900}, {120, 860},
	}
	partial_seen := false
	full_seen := false
	for move in moves {
		terrain_clip_update_at(0, move[0], move[1], 0)

		sync.mutex_lock(&state.lock)
		clip := &state.clip
		n := int(clip.level_count)
		for l in 0 ..< n {
			cur := state.dirty_count[l]
			base := l * int(TERRAIN_CLIP_SAMPLES)
			src := clip.blocks[base:base + int(TERRAIN_CLIP_SAMPLES)]
			if cur == seen_count[l] {
				// No rebuild touched this level: it must be byte-identical.
				for i in 0 ..< int(TERRAIN_CLIP_SAMPLES) {
					if prev[base + i] != src[i] {
						testing.fail_now(t, "unchanged level changed")
					}
				}
			} else {
				// Replay the same catch-up the uploader does: start from the previous
				// physical block and apply the recorded rects (or the whole block on full).
				copy(sim, prev[base:base + int(TERRAIN_CLIP_SAMPLES)])
				full := false
				for s in seen_count[l] ..< cur {
					e := &state.dirty_history[l][u32(s % u64(TERRAIN_DIRTY_HISTORY))]
					if e.full do full = true
				}
				if full {
					full_seen = true
					copy(sim, src)
				} else {
					partial_seen = true
					for s in seen_count[l] ..< cur {
						e := &state.dirty_history[l][u32(s % u64(TERRAIN_DIRTY_HISTORY))]
						for r in e.rects[:int(e.count)] {
							for y in int(r.y0) ..< int(r.y1) {
								row := y * width
								copy(sim[row + int(r.x0):row + int(r.x1)], src[row + int(r.x0):row + int(r.x1)])
							}
						}
					}
				}
				mismatch := -1
				for i in 0 ..< int(TERRAIN_CLIP_SAMPLES) {
					if sim[i] != src[i] {
						mismatch = i
						break
					}
				}
				testing.expectf(t, mismatch < 0, "level %d slot %d: dirty replay %v != built %v",
					l, mismatch, mismatch >= 0 ? sim[mismatch] : 0, mismatch >= 0 ? src[mismatch] : 0)
			}
			seen_count[l] = cur
		}
		for l in 0 ..< n {
			copy(prev[l * int(TERRAIN_CLIP_SAMPLES):], clip.blocks[l * int(TERRAIN_CLIP_SAMPLES):])
		}
		sync.mutex_unlock(&state.lock)
	}

	testing.expect(t, partial_seen, "expected at least one strip-only rebuild")
	testing.expect(t, full_seen, "expected a jump wider than the window to force a full rebuild")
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

// The static seam weld marks, per edge, the coarser neighbour's level when the
// chunk across that edge is coarser (so the vertex shader drops the edge height
// onto the coarser lattice). Verify the CPU neighbour probe against a brute-force
// scan of the leaf set. This data is what keeps seams watertight without any
// eye-dependent morph, so it must be exact.
@(test)
terrain_weld_edge_flags_correct :: proc(t: ^testing.T) {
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

	neighbour_level :: proc(clip: ^Terrain_Clip_State, cells, cx, cz: int) -> int {
		if cx < 0 || cz < 0 || cx >= cells || cz >= cells do return -1
		if c := testclip_chunk_at(clip, cx, cz); c != nil {
			l := 0
			for s := c.step; s > 1; s >>= 1 do l += 1
			return l
		}
		return -1
	}
	byte_at :: proc(packed: u32, shift: u32) -> int { return int((packed >> shift) & 0xFF) }

	welded := 0
	for i in 0 ..< int(clip.chunk_count) {
		c := &clip.chunks[i]
		level := 0
		for s := c.step; s > 1; s >>= 1 do level += 1
		cx0 := int(c.coord[0])
		cz0 := int(c.coord[1])
		sx := int(c.size[0])
		szz := int(c.size[1])
		midx := cx0 + sx / 2
		midz := cz0 + szz / 2

		nn := neighbour_level(clip, int(cells), cx0 - 1, midz)
		pn := neighbour_level(clip, int(cells), cx0 + sx, midz)
		nz := neighbour_level(clip, int(cells), midx, cz0 - 1)
		pz := neighbour_level(clip, int(cells), midx, cz0 + szz)
		exp_nx := nn > level ? nn : 0
		exp_px := pn > level ? pn : 0
		exp_nz := nz > level ? nz : 0
		exp_pz := pz > level ? pz : 0

		testing.expectf(t, byte_at(c.edges_x, 0) == exp_nx, "chunk %d -X edge %d != %d", i, byte_at(c.edges_x, 0), exp_nx)
		testing.expectf(t, byte_at(c.edges_x, 8) == exp_px, "chunk %d +X edge %d != %d", i, byte_at(c.edges_x, 8), exp_px)
		testing.expectf(t, byte_at(c.edges_z, 0) == exp_nz, "chunk %d -Z edge %d != %d", i, byte_at(c.edges_z, 0), exp_nz)
		testing.expectf(t, byte_at(c.edges_z, 8) == exp_pz, "chunk %d +Z edge %d != %d", i, byte_at(c.edges_z, 8), exp_pz)
		if exp_nx + exp_px + exp_nz + exp_pz > 0 do welded += 1
	}
	testing.expectf(t, welded > 0, "expected at least one welded (fine-next-to-coarse) chunk")
}

// The camera-windowed height block is a fixed sample grid per level. Every leaf
// the stateless distance quadtree can emit must fit inside its level's block (plus
// the morph/weld scan margin) after the window centre is rounded to a sample. If
// it does not, the vertex shader clamps to the block edge and the chunk shears and
// pops as the camera recentres - the window must be sized from the live LOD reach.
@(test)
terrain_window_covers_lod_leaf_reach :: proc(t: ^testing.T) {
	q := int(TERRAIN_CHUNK_QUADS)
	cells := 1600 // the 2 m / 100-chunk map size (windowed store)
	sub: f32 = TERRAIN_LOD_SUBDIVIDE_MAX
	max_level := terrain_clip_max_level_for_cells(cells)
	half := int(TERRAIN_CLIP_GRID) / 2
	apron := int(TERRAIN_CLIP_APRON)
	width := int(TERRAIN_CLIP_WIDTH)
	eyes := [][2]f32 {
		{0, 0}, {0.5, 0.5}, {17.3, 5.9}, {400.5, 399.5},
		{800, 800}, {1234.6, 777.2}, {1599.5, 1599.5},
	}
	checked := 0
	for eye in eyes {
		for level in 0 ..= max_level {
			step := 1 << uint(level)
			side := q << uint(level)
			// Mirror terrain_clip_fill_level_blocks' rounded window centre.
			bx := int(math.floor(f64(eye[0] / f32(step)) + 0.5)) * step
			bz := int(math.floor(f64(eye[1] / f32(step)) + 0.5)) * step
			bx0 := bx - (half + apron) * step
			bz0 := bz - (half + apron) * step
			bx1 := bx0 + (width - 1) * step
			bz1 := bz0 + (width - 1) * step
			node_x0, node_z0, n, _ := terrain_gpu_node_range(cells, level, sub, 0, eye[0], eye[1])
			for jz in 0 ..< n {
				for jx in 0 ..< n {
					ix := node_x0 + jx
					iz := node_z0 + jz
					ox := ix * side
					oz := iz * side
					if ox >= cells || oz >= cells do continue
					if !terrain_gpu_node_is_leaf(level, ix, iz, eye[0], eye[1], sub, max_level) do continue
					checked += 1
					// The shader morph/weld may sample up to TERRAIN_MORPH_SCAN_MARGIN
					// block samples beyond the leaf footprint.
					lo_x := ox - TERRAIN_MORPH_SCAN_MARGIN * step
					hi_x := ox + side + TERRAIN_MORPH_SCAN_MARGIN * step
					lo_z := oz - TERRAIN_MORPH_SCAN_MARGIN * step
					hi_z := oz + side + TERRAIN_MORPH_SCAN_MARGIN * step
					testing.expectf(t,
						lo_x >= bx0 && hi_x <= bx1 && lo_z >= bz0 && hi_z <= bz1,
						"level %d leaf (%d,%d) reach [%d,%d]x[%d,%d] outside block [%d,%d]x[%d,%d] (eye %.2f,%.2f)",
						level, ix, iz, lo_x, hi_x, lo_z, hi_z, bx0, bx1, bz0, bz1, eye[0], eye[1])
				}
			}
		}
	}
	testing.expectf(t, checked > 0, "no leaves checked")
}

// testclip_expect_bounds checks every chunk's stored AABB encloses every height
// sample it renders. Called after a fresh build and again after camera moves so a
// stale/incorrectly reused bound is caught.
@(private)
testclip_expect_bounds :: proc(t: ^testing.T, clip: ^Terrain_Clip_State, tag: string) {
	q := int(TERRAIN_CHUNK_QUADS)
	for i in 0 ..< int(clip.chunk_count) {
		chunk := &clip.chunks[i]
		width := int(chunk.page[3])
		testing.expectf(
			t, chunk.min_y <= chunk.max_y, "%s: chunk %d bounds %v..%v", tag, i, chunk.min_y, chunk.max_y,
		)
		base := int(chunk.page[0])
		// The block is a ring: physical slot = (local + ring) % width, ring packed in
		// the high 16 bits of the chunk edge words.
		ring_x := int((chunk.edges_x >> 16) & 0xFFFF)
		ring_z := int((chunk.edges_z >> 16) & 0xFFFF)
		blx := (int(chunk.coord[0]) - int(chunk.page[1])) / int(chunk.step)
		blz := (int(chunk.coord[1]) - int(chunk.page[2])) / int(chunk.step)
		for lz in blz ..< blz + q + 1 {
			pz := terrain_ring_index(lz, ring_z, width)
			for lx in blx ..< blx + q + 1 {
				px := terrain_ring_index(lx, ring_x, width)
				h := clip.blocks[base + pz * width + px]
				testing.expectf(
					t, h >= chunk.min_y && h <= chunk.max_y,
					"%s: chunk %d height %v out of [%v,%v]", tag, i, h, chunk.min_y, chunk.max_y,
				)
			}
		}
	}
}

// Chunk AABBs enclose every rendered vertex of the chunk, including after the
// camera moves (which reuses the cached AABB of each unchanged leaf).
@(test)
terrain_chunk_bounds_enclose_heights :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(256) // > TERRAIN_UNIFORM_MAX_CELLS: quadtree, exercising AABB reuse
	desc, heights := testclip_desc(cells, 1, testclip_ramp)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")

	terrain_clip_update_at(0, 128, 128, 0)
	// Move across several cells so the rebuild runs and reuses cached AABBs.
	terrain_clip_update_at(0, 131, 128, 0)
	terrain_clip_update_at(0, 133, 130, 0)
	terrain_clip_update_at(0, 140, 138, 0)

	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	defer sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
	clip := &TERRAIN_MESHES[0].clip
	testing.expect(t, int(clip.chunk_count) <= TERRAIN_CHUNK_CAP, "chunk cap respected")
	testclip_expect_bounds(t, clip, "after-moves")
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
	testing.expect(t, clip.chunk_count < unbounded, "view distance must drop chunks")
	// The drawn set extends one margin ring beyond the view distance so the outer
	// boundary sits in fog; within that ring nothing may exceed view + margin.
	limit := view * (1 + f32(TERRAIN_VIEW_MARGIN))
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
		testing.expectf(t, max(dx, dz) <= limit + 0.5, "chunk %d nearest %v > %v", i, max(dx, dz), limit)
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

// End-to-end guard for the terrain AABB frustum path: build the real quadtree,
// then run the exact AABB test TerrainCull.comp uses (aabb_frustum_state) with
// planes from a real perspective view-projection. Leaves wholly behind the camera
// must be rejected and leaves in front kept, so a wrong per-chunk AABB (or a
// broken plane extraction) fails here without a GPU.
@(test)
terrain_emitted_chunks_frustum_cull :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(1024)
	desc, heights := testclip_desc(cells, 1, testclip_flat)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")

	// Camera at the world centre on the flat surface, looking down -Z. A view
	// distance past the world emits every leaf, so both halves are candidates.
	eye := [3]f32{512, 0, 512}
	terrain_clip_update_at(0, eye.x, eye.z, 2000)

	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	defer sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
	state := &TERRAIN_MESHES[0]
	clip := &state.clip
	cell := state.cell_size
	origin := state.origin

	// Pure-translation view to the eye, so the camera looks down -Z with the same
	// perspective the renderer builds (mat4_perspective is z in [0,1]).
	view := mth.MAT4_IDENTITY
	view[12] = -eye.x
	view[13] = -eye.y
	view[14] = -eye.z
	vp := mat4_mul(mat4_perspective(math.PI / 3, 1.0, 0.1, 5000.0), view)
	planes := frustum_planes_from_view_proj(vp)

	behind := 0
	front := 0
	for i in 0 ..< int(clip.chunk_count) {
		c := &clip.chunks[i]
		mn := mth.Vec3 {
			origin.x + f32(c.coord[0]) * cell,
			c.min_y,
			origin.z + f32(c.coord[1]) * cell,
		}
		mx := mth.Vec3 {
			origin.x + f32(c.coord[0] + i32(c.size[0])) * cell,
			c.max_y,
			origin.z + f32(c.coord[1] + i32(c.size[1])) * cell,
		}
		vis := aabb_frustum_state(mn, mx, planes)
		// Wholly behind the camera's near plane: must be rejected.
		if mn.z > eye.z + 1 {
			behind += 1
			testing.expectf(t, vis == 0, "chunk %d wholly behind the camera survived (state %d)", i, vis)
		}
		// Wholly in front and straddling the view axis: must survive. Chunk edges
		// land on the axis (multiples of the chunk size), so the test is inclusive.
		if mx.z < eye.z - 1 && mn.x <= eye.x && mx.x >= eye.x {
			front += 1
			testing.expectf(t, vis != 0, "chunk %d in front of the camera was culled", i)
		}
	}
	testing.expect(t, behind > 0, "expected leaves wholly behind the camera")
	testing.expect(t, front > 0, "expected leaves in front of the camera")
}

	// Bilinear sample of a chunk's block on a lattice of `spacing` world cells (mirrors
	// Terrain.vert sample_lattice_bilinear).
	@(private)
	tt_block_bilinear :: proc(clip: ^Terrain_Clip_State, c: ^Terrain_Cull_Chunk, gx, gz: int, spacing: int) -> f32 {
		x0 := (gx / spacing) * spacing
		z0 := (gz / spacing) * spacing
		tx := f32(gx - x0) / f32(spacing)
		tz := f32(gz - z0) / f32(spacing)
		h00 := tt_block_height(clip, c, x0, z0)
		h10 := tt_block_height(clip, c, x0 + spacing, z0)
		h01 := tt_block_height(clip, c, x0, z0 + spacing)
		h11 := tt_block_height(clip, c, x0 + spacing, z0 + spacing)
		a := h00 + (h10 - h00) * tx
		b := h01 + (h11 - h01) * tx
		return a + (b - a) * tz
	}

	// A coarse neighbour's rendered (morphed) lattice vertex (mirrors Terrain.vert
	// coarse_vertex_y). `cs` is the coarse step; the coarse chunk's extent is cs*quads.
	@(private)
	tt_coarse_vertex_y :: proc(
		clip: ^Terrain_Clip_State, c: ^Terrain_Cull_Chunk, ex, ez, cs: int,
		eye: [2]f32, subdivide: f32,
	) -> f32 {
		raw := tt_block_height(clip, c, ex, ez)
		extent := f32(cs * int(TERRAIN_CHUNK_QUADS))
		dx := f32(ex) - eye[0]
		dz := f32(ez) - eye[1]
		dist := math.sqrt(dx * dx + dz * dz)
		k: f32 = 0
		if subdivide > 0 {
			subdist := subdivide * extent
			k = clamp((dist - subdist) / subdist, 0, 1)
		}
		parent := tt_block_bilinear(clip, c, ex, ez, 2 * cs)
		return raw + (parent - raw) * k
	}

	// Height on a welded edge, sampled from a chunk's block on a coarser lattice of
	// `cs` cells, repeating the coarse chunk's morph (mirrors Terrain.vert
	// weld_edge_x/weld_edge_z). Used to verify a fine chunk's welded edge equals the
	// coarse neighbour's rendered edge at the same eye.
	@(private)
	tt_weld_x :: proc(
		clip: ^Terrain_Clip_State, c: ^Terrain_Cull_Chunk, gx, gz, cs: int,
		eye: [2]f32, subdivide: f32,
	) -> f32 {
		z0 := (gz / cs) * cs
		z1 := z0 + cs
		h0 := tt_coarse_vertex_y(clip, c, gx, z0, cs, eye, subdivide)
		h1 := tt_coarse_vertex_y(clip, c, gx, z1, cs, eye, subdivide)
		return h0 + (h1 - h0) * (f32(gz - z0) / f32(cs))
	}

	@(private)
	tt_weld_z :: proc(
		clip: ^Terrain_Clip_State, c: ^Terrain_Cull_Chunk, gx, gz, cs: int,
		eye: [2]f32, subdivide: f32,
	) -> f32 {
		x0 := (gx / cs) * cs
		x1 := x0 + cs
		h0 := tt_coarse_vertex_y(clip, c, x0, gz, cs, eye, subdivide)
		h1 := tt_coarse_vertex_y(clip, c, x1, gz, cs, eye, subdivide)
		return h0 + (h1 - h0) * (f32(gx - x0) / f32(cs))
	}

	// Height a chunk samples from its level block at a world cell (mirrors the
	// shader's block indexing).
	@(private)
	tt_block_height :: proc(clip: ^Terrain_Clip_State, c: ^Terrain_Cull_Chunk, cx, cz: int) -> f32 {
		width := int(c.page[3])
		base := int(c.page[0])
		bx := int(c.page[1])
		bz := int(c.page[2])
		step := int(c.step)
		level := 0
		for s := step; s > 1; s >>= 1 do level += 1
		lx := (cx - bx) / step
		lz := (cz - bz) / step
		// The block is a ring: physical slot = (local + ring) % width.
		px := terrain_ring_index(lx, int(clip.level_ring_x[level]), width)
		pz := terrain_ring_index(lz, int(clip.level_ring_z[level]), width)
		return clip.blocks[base + pz*width + px]
	}

	// At a fine/coarse LOD seam the fine chunk's welded edge must coincide with the
	// coarse neighbour's *rendered* (morphed) edge. This walks the real build: for
	// every edge whose neighbour is coarser, the fine welded height must equal the
	// coarse chunk's edge sampled from its own block. The eye makes the morph active,
	// so a regression in the weld, block indexing or LOD selection fails here without
	// a GPU.
	@(test)
	terrain_real_build_lod_seams_watertight :: proc(t: ^testing.T) {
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
		q := int(TERRAIN_CHUNK_QUADS)
		eye := [2]f32{512, 512} // mirrors the terrain_clip_update_at camera above

		checked := 0
		worst: f32 = 0
		for a in 0 ..< int(clip.chunk_count) {
			fa := &clip.chunks[a]
			cx0 := int(fa.coord[0])
			cz0 := int(fa.coord[1])
			sx := int(fa.size[0])
			szz := int(fa.size[1])
			midx := cx0 + sx / 2
			midz := cz0 + szz / 2
			for side in 0 ..< 4 {
				px, pz: int
				switch side {
				case 0: px, pz = cx0 + sx, midz
				case 1: px, pz = cx0 - 1, midz
				case 2: px, pz = midx, cz0 + szz
				case:   px, pz = midx, cz0 - 1
				}
				if px < 0 || pz < 0 || px >= int(cells) || pz >= int(cells) do continue
				nb := testclip_chunk_at(clip, px, pz)
				if nb == nil || nb == fa || nb.step <= fa.step do continue
				checked += 1
				cs := int(nb.step)
				for j in 0 ..= q {
					gx, gz: int
					switch side {
					case 0: gx, gz = cx0 + sx, cz0 + j * int(fa.step)
					case 1: gx, gz = cx0, cz0 + j * int(fa.step)
					case 2: gx, gz = cx0 + j * int(fa.step), cz0 + szz
					case:   gx, gz = cx0 + j * int(fa.step), cz0
					}
					if gx < 0 || gz < 0 || gx > int(cells) || gz > int(cells) do continue
					fine_h, coarse_h: f32
					switch side {
					case 0, 1:
						fine_h = tt_weld_x(clip, fa, gx, gz, cs, eye, TERRAIN_LOD_SUBDIVIDE_RUNTIME)
						coarse_h = tt_weld_x(clip, nb, gx, gz, cs, eye, TERRAIN_LOD_SUBDIVIDE_RUNTIME)
					case:
						fine_h = tt_weld_z(clip, fa, gx, gz, cs, eye, TERRAIN_LOD_SUBDIVIDE_RUNTIME)
						coarse_h = tt_weld_z(clip, nb, gx, gz, cs, eye, TERRAIN_LOD_SUBDIVIDE_RUNTIME)
					}
					d := abs(fine_h - coarse_h)
					if d > worst do worst = d
				}
			}
		}

		testing.expectf(t, checked > 0, "expected fine/coarse seam edges to check")
		testing.expectf(t, worst < 1e-3, "seam height mismatch: %v", worst)
	}

// The background builder targets a second clip buffer. Building into it must
// reproduce the published clip exactly (leaf set, order, height blocks) for the
// same eye and revision, because publish swaps whole structs and the upload reads
// whatever `clip` points at. This pins the copy/seed path a two-buffer build needs
// and that an in-place rebuild does not.
@(test)
terrain_two_buffer_build_matches_in_place :: proc(t: ^testing.T) {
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
	state := &TERRAIN_MESHES[0]
	clip := &state.clip
	testing.expect(t, clip.valid, "published clip valid")
	expect_count := int(clip.chunk_count)
	expect_levels := int(clip.level_count)
	testing.expectf(t, expect_count > 0, "expected published chunks")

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
		prev          = clip^,
	}
	testing.expect(t, terrain_clip_build_into(&req, &state.clip_build, false), "two-buffer build")
	built := &state.clip_build

	testing.expect_value(t, int(built.chunk_count), expect_count)
	testing.expect_value(t, int(built.level_count), expect_levels)
	testing.expect_value(t, built.center_cell, clip.center_cell)
	testing.expect_value(t, built.uniform, clip.uniform)
	for i in 0 ..< expect_count {
		a := clip.chunks[i]
		b := built.chunks[i]
		testing.expectf(
			t,
			a.coord == b.coord && a.size == b.size && a.step == b.step &&
			a.min_y == b.min_y && a.max_y == b.max_y && a.page == b.page &&
			a.edges_x == b.edges_x && a.edges_z == b.edges_z,
			"chunk %d differs between in-place and two-buffer build",
			i,
		)
	}

	block_count := int(TERRAIN_CLIP_SAMPLES) * expect_levels
	match := true
	for i in 0 ..< block_count {
		if clip.blocks[i] != built.blocks[i] {
			match = false
			break
		}
	}
	testing.expect(t, match, "height blocks differ between in-place and two-buffer build")
}

// The async service must publish a camera-driven rebuild without the caller
// waiting for the build: after a cell crossing, polling the service eventually
// recentres the published clip (via the worker's done -> swap handoff). The
// inline fallback also satisfies this, so the test does not require the worker to
// be available.
@(test)
terrain_async_build_publishes_on_camera_move :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(1024)
	desc, heights := testclip_desc(cells, 1, testclip_ramp)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")

	// The first build runs inline and is published immediately.
	terrain_clip_service_async(0, 512, 512, 0)
	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	gen0 := TERRAIN_MESHES[0].clip.build_generation
	center0 := TERRAIN_MESHES[0].clip.center_cell
	sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
	testing.expect_value(t, center0, [2]i32{512, 512})

	// A cell crossing hands the rebuild to the worker; no synchronous update.
	terrain_clip_service_async(0, 640, 640, 0)

	published := false
	for _ in 0 ..< 5000 {
		terrain_clip_service_async(0, 640, 640, 0)
		sync.mutex_lock(&TERRAIN_MESHES[0].lock)
		center := TERRAIN_MESHES[0].clip.center_cell
		gen := TERRAIN_MESHES[0].clip.build_generation
		sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
		if center == ([2]i32{640, 640}) && gen > gen0 {
			published = true
			break
		}
		time.sleep(1 * time.Millisecond)
	}
	testing.expect(t, published, "async build never published the new camera cell")
}

// ---------------------------------------------------------------------------
//* Tiled source page pool

// A quadratic field: a seam between two source tiles cannot coincide by accident
// with a linear field.
@(private)
testpaged_quad :: proc(width, x, z: int) -> f32 {
	fx := f32(x)
	fz := f32(z)
	return fx*fx*0.011 + fz*fz*0.007 + fx*fz*0.003 - fz*0.4
}

@(private)
Test_Tiled_Source :: struct {
	field:    []f32,
	cells:    int,
	mips:     [Core.TERRAIN_SOURCE_MAX_MIPS]Core.Terrain_Source_Mip,
	mip_count: u32,
}

@(private)
test_tiled_read_tile :: proc(user: rawptr, mip, tile: u32, out: [^]f32) -> bool {
	src := cast(^Test_Tiled_Source)user
	m := src.mips[mip]
	t := int(m.tile_cells)
	axis := t + int(m.overlap)
	step := int(m.step)
	tiles_x := int(m.tiles_x)
	tx := int(tile) % tiles_x
	tz := int(tile) / tiles_x
	span := t * step
	for lz in 0 ..< axis {
		wz := min(tz * span + lz * step, src.cells)
		for lx in 0 ..< axis {
			wx := min(tx * span + lx * step, src.cells)
			out[lz * axis + lx] = src.field[wz * (src.cells + 1) + wx]
		}
	}
	return true
}

@(private)
test_tiled_desc :: proc(
	src: ^Test_Tiled_Source,
	steps: []u32,
	tile_cells: u32,
) -> Core.Terrain_Source_Desc {
	src.mips = {}
	src.mip_count = u32(len(steps))
	for step, i in steps {
		span := int(tile_cells) * int(step)
		tiles := max((src.cells + span - 1) / span, 1)
		src.mips[i] = Core.Terrain_Source_Mip {
			step       = step,
			tile_cells = tile_cells,
			tiles_x    = u32(tiles),
			tiles_z    = u32(tiles),
			overlap    = 1,
			format     = .F32,
			tile_count = u32(tiles * tiles),
		}
	}
	desc := Core.Terrain_Source_Desc {
		version   = 1,
		cells     = u32(src.cells),
		cell_size = 1.0,
		mip_count = src.mip_count,
		read_tile = test_tiled_read_tile,
		user      = rawptr(src),
	}
	for i in 0 ..< int(src.mip_count) do desc.mips[i] = src.mips[i]
	return desc
}

// The paged source fill must be byte-identical to the full-field fill for the
// same eye. The source uses tiny tiles (8 samples) so the 48-page pool evicts
// constantly, exercising the miss/evict path as well as mip selection.
@(test)
terrain_paged_source_matches_full_field :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	// Above TERRAIN_UNIFORM_MAX_CELLS so both paths use the quadtree/windowed
	// store (a uniform world has one absolute block, not per-level blocks).
	cells := u32(256)
	desc, heights := testclip_desc(cells, 1, testpaged_quad)
	defer delete(heights)

	// Full-field reference build (the CPU oracle).
	testing.expect(t, terrain_mesh_set(&desc), "full field staged")
	terrain_clip_update_at(0, 128, 128, 0)
	full_blocks := make([]f32, int(TERRAIN_CLIP_SAMPLES) * int(TERRAIN_CLIP_LEVELS))
	defer delete(full_blocks)
	full_count := 0
	{
		sync.mutex_lock(&TERRAIN_MESHES[0].lock)
		full_count = int(TERRAIN_MESHES[0].clip.level_count) * int(TERRAIN_CLIP_SAMPLES)
		copy(full_blocks, TERRAIN_MESHES[0].clip.blocks[:full_count])
		sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
	}

	// Same field through a tiled source (several mips, tiny tiles).
	terrain_mesh_clear_at(0)
	src_state := Test_Tiled_Source{field = heights, cells = int(cells)}
	src_desc := test_tiled_desc(&src_state, []u32{1, 2, 4, 8}, 8)
	mdesc := Core.Terrain_Mesh_Desc{
		cell_size = 1.0,
		source    = &src_desc,
	}
	testing.expect(t, terrain_mesh_set(&mdesc), "tiled source staged")
	terrain_clip_update_at(0, 128, 128, 0)

	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	defer sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
	state := &TERRAIN_MESHES[0]
	testing.expect(t, state.source_enabled, "source instance active")
	testing.expect_value(t, len(state.heights), 0)
	clip := &state.clip
	testing.expect(t, clip.valid, "paged clip valid")
	got_count := int(clip.level_count) * int(TERRAIN_CLIP_SAMPLES)
	testing.expect_value(t, got_count, full_count)
	mismatch := -1
	for i in 0 ..< min(got_count, full_count) {
		if clip.blocks[i] != full_blocks[i] {
			mismatch = i
			break
		}
	}
	testing.expectf(t, mismatch < 0, "paged block sample %d = %v, full = %v", mismatch,
		mismatch >= 0 ? clip.blocks[mismatch] : 0, mismatch >= 0 ? full_blocks[mismatch] : 0)
}

// A world far above the full-pyramid cap builds the windowed store from a
// procedural source with no full-field allocation.
@(private)
Test_Proc_Source :: struct {
	cells: int,
	mips:  [Core.TERRAIN_SOURCE_MAX_MIPS]Core.Terrain_Source_Mip,
}

@(private)
test_proc_read_tile :: proc(user: rawptr, mip, tile: u32, out: [^]f32) -> bool {
	src := cast(^Test_Proc_Source)user
	m := src.mips[mip]
	t := int(m.tile_cells)
	axis := t + int(m.overlap)
	step := int(m.step)
	tiles_x := int(m.tiles_x)
	tx := int(tile) % tiles_x
	tz := int(tile) / tiles_x
	span := t * step
	for lz in 0 ..< axis {
		wz := min(tz * span + lz * step, src.cells)
		for lx in 0 ..< axis {
			wx := min(tx * span + lx * step, src.cells)
			out[lz * axis + lx] = terrain_test_height(wx, wz)
		}
	}
	return true
}

@(test)
terrain_source_world_above_ram_cap_builds_windowed :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := 4096 // above TERRAIN_GPU_BUILD_MAX_CELLS (1536)
	tile_cells := u32(256)
	tiles := max((cells + int(tile_cells) - 1) / int(tile_cells), 1)
	src_state := Test_Proc_Source{cells = cells}
	src_state.mips[0] = Core.Terrain_Source_Mip{
		step       = 1,
		tile_cells = tile_cells,
		tiles_x    = u32(tiles),
		tiles_z    = u32(tiles),
		overlap    = 1,
		format     = .F32,
		tile_count = u32(tiles * tiles),
	}
	src_desc := Core.Terrain_Source_Desc{
		version   = 1,
		cells     = u32(cells),
		cell_size = 1.0,
		mip_count = 1,
		read_tile = test_proc_read_tile,
		user      = rawptr(&src_state),
	}
	src_desc.mips[0] = src_state.mips[0]
	mdesc := Core.Terrain_Mesh_Desc{cell_size = 1.0, source = &src_desc}
	testing.expect(t, terrain_mesh_set(&mdesc), "procedural source staged")

	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	defer sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
	state := &TERRAIN_MESHES[0]
	testing.expect_value(t, len(state.heights), 0)
	clip := &state.clip_build
	req := Terrain_Clip_Request{
		source        = &state.build_source,
		cells         = int(state.cells),
		cell_size     = state.cell_size,
		origin        = state.origin,
		revision      = state.revision,
		eye_x         = 2048,
		eye_z         = 2048,
		view_distance = 0,
		generation    = state.clip_generation + 1,
		prev          = state.clip,
	}
	testing.expect(t, terrain_clip_build_windowed(clip, &req, int(state.cells), 2048, 2048), "windowed source build")
	testing.expect(t, clip.gpu_windowed, "windowed flag")
	testing.expect(t, clip.level_count > 0, "levels built")
	nonzero := false
	bad := -1
	bad_value := f32(0)
	for l in 0 ..< int(clip.level_count) {
		base := l * int(TERRAIN_CLIP_SAMPLES)
		for j in 0 ..< int(TERRAIN_CLIP_SAMPLES) {
			h := clip.blocks[base + j]
			if h != 0 do nonzero = true
			// The procedural source is bounded to |h| < 100; catch an
			// uninitialized/misdecoded block sample.
			if !(h > -1000 && h < 1000) && bad < 0 {
				bad = base + j
				bad_value = h
			}
		}
	}
	testing.expect(t, nonzero, "source blocks carried generated heights")
	testing.expectf(t, bad < 0, "block sample %d = %v is outside the source range", bad, bad_value)
}

// A 40 km world streams a 12 km camera walk: each windowed rebuild rolls the
// paged blocks from the tiled source (no full-field allocation), keeps every
// level bounded, and matches the procedural field at the far end of the walk.
@(test)
terrain_large_world_streams_across_ten_km_walk :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := 40000
	tile_cells := u32(256)
	src_state := Test_Proc_Source{cells = cells}
	src_desc := Core.Terrain_Source_Desc{
		version   = 1,
		cells     = u32(cells),
		cell_size = 1.0,
		read_tile = test_proc_read_tile,
		user      = rawptr(&src_state),
	}
	mi := 0
	step := u32(1)
	for step <= u32(cells) && mi < Core.TERRAIN_SOURCE_MAX_MIPS {
		span := int(tile_cells) * int(step)
		tiles := max((cells + span - 1) / span, 1)
		src_state.mips[mi] = Core.Terrain_Source_Mip{
			step       = step,
			tile_cells = tile_cells,
			tiles_x    = u32(tiles),
			tiles_z    = u32(tiles),
			overlap    = 1,
			format     = .F32,
			tile_count = u32(tiles * tiles),
		}
		src_desc.mips[mi] = src_state.mips[mi]
		mi += 1
		if step > u32(cells) / 2 do break
		step *= 2
	}
	src_desc.mip_count = u32(mi)
	mdesc := Core.Terrain_Mesh_Desc{cell_size = 1.0, source = &src_desc}
	testing.expect(t, terrain_mesh_set(&mdesc), "40 km source staged")

	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	defer sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
	state := &TERRAIN_MESHES[0]
	testing.expect_value(t, len(state.heights), 0)
	width := int(TERRAIN_CLIP_WIDTH)

	for eye_x := 0; eye_x <= 12000; eye_x += 1000 {
		prev := state.clip
		state.clip, state.clip_build = state.clip_build, state.clip
		clip := &state.clip
		req := Terrain_Clip_Request{
			source        = &state.build_source,
			cells         = int(state.cells),
			cell_size     = state.cell_size,
			origin        = state.origin,
			revision      = state.revision,
			eye_x         = f32(eye_x),
			eye_z         = 5000,
			view_distance = 0,
			generation    = state.clip_generation + 1,
			prev          = prev,
		}
		testing.expectf(t, terrain_clip_build_windowed(clip, &req, int(state.cells), f32(eye_x), 5000), "walk build at %d", eye_x)
		testing.expect(t, clip.gpu_windowed, "windowed flag")
		testing.expect(t, clip.level_count > 0, "levels built")
		clip.build_revision = state.revision
		clip.build_view_distance = req.view_distance
		for l in 0 ..< int(clip.level_count) {
			base := l * int(TERRAIN_CLIP_SAMPLES)
			level_step := 1 << uint(l)
			for j in 0 ..< int(TERRAIN_CLIP_SAMPLES) {
				h := clip.blocks[base + j]
				testing.expectf(t, h > -1000 && h < 1000, "eye %d level %d sample %d = %v", eye_x, l, j, h)
			}
			points := [3][2]int{{0, 0}, {width / 2, width / 2}, {width - 1, width - 1}}
			for p in points {
				px := terrain_ring_index(p.x, int(clip.level_ring_x[l]), width)
				pz := terrain_ring_index(p.y, int(clip.level_ring_z[l]), width)
				wx := clamp(int(clip.gpu_block_x0[l]) + p.x * level_step, 0, cells)
				wz := clamp(int(clip.gpu_block_z0[l]) + p.y * level_step, 0, cells)
				testing.expectf(t, clip.blocks[base + pz * width + px] == terrain_test_height(wx, wz), "eye %d level %d sample (%d,%d)", eye_x, l, p.x, p.y)
			}
		}
	}
}

// A source whose base mip is coarser than the render grid (base step > 1) must
// still fill every level block with the field's values, never stale/uninitialized
// memory. This mirrors the 2 m/16-bit default `.bmap` policy.
@(test)
terrain_coarse_base_source_blocks_stay_bounded :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := 1000
	desc, heights := testclip_desc(u32(cells), 1, testpaged_quad)
	defer delete(heights)

	src_state := Test_Tiled_Source{field = heights, cells = cells}
	src_desc := test_tiled_desc(&src_state, []u32{4, 8, 16, 32, 64}, 16)
	mdesc := Core.Terrain_Mesh_Desc{cell_size = 1.0, source = &src_desc}
	testing.expect(t, terrain_mesh_set(&mdesc), "coarse source staged")

	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	defer sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
	state := &TERRAIN_MESHES[0]
	clip := &state.clip_build
	req := Terrain_Clip_Request{
		source        = &state.build_source,
		cells         = int(state.cells),
		cell_size     = state.cell_size,
		origin        = state.origin,
		revision      = state.revision,
		eye_x         = 500,
		eye_z         = 500,
		view_distance = 0,
		generation    = state.clip_generation + 1,
		prev          = state.clip,
	}
	testing.expect(t, terrain_clip_build_windowed(clip, &req, int(state.cells), 500, 500), "coarse windowed build")

	bad_index := -1
	bad_value := f32(0)
	for l in 0 ..< int(clip.level_count) {
		base := l * int(TERRAIN_CLIP_SAMPLES)
		for j in 0 ..< int(TERRAIN_CLIP_SAMPLES) {
			h := clip.blocks[base + j]
			// The quadratic field peaks near 2e4 on this grid; anything far
			// outside that is stale/uninitialized memory.
			if !(h > -1e7 && h < 1e7) && bad_index < 0 {
				bad_index = base + j
				bad_value = h
			}
		}
	}
	testing.expectf(t, bad_index < 0, "block sample %d = %v is not a field value", bad_index, bad_value)
}

// A tiled source whose finest mip step is coarser than the block step still
// feeds the near LOD: it must interpolate between the mip's lattice samples
// rather than repeat the lower neighbour.
@(test)
terrain_tiled_source_interpolates_coarser_mip_for_finer_block :: proc(t: ^testing.T) {
	cells := 32
	width := cells + 1
	field := make([]f32, width * width)
	defer delete(field)
	for z in 0 ..< width {
		for x in 0 ..< width do field[z * width + x] = testpaged_quad(width, x, z)
	}

	src_state := Test_Tiled_Source{field = field, cells = cells}
	desc := test_tiled_desc(&src_state, []u32{2, 4, 8}, 8)
	pool: Terrain_Source_Pool
	testing.expect(t, terrain_source_pool_init(&pool, &desc, context.allocator), "pool init")
	defer terrain_source_pool_destroy(&pool)

	// Step-1 block, step-2 finest mip: (5,3) is the centre of the cell whose
	// corners are authored (4,2), (6,2), (4,4), (6,4).
	got := terrain_source_pool_sample(&pool, 1, 5, 3)
	h00 := field[2 * width + 4]
	h10 := field[2 * width + 6]
	h01 := field[4 * width + 4]
	h11 := field[4 * width + 6]
	top := h00 + (h10 - h00) * 0.5
	bottom := h01 + (h11 - h01) * 0.5
	expect := top + (bottom - top) * 0.5
	testing.expectf(t, abs(got - expect) < 1e-4, "bilinear sample = %v want %v", got, expect)

	// Step-2 block: world cell (4,2) lands on the lattice and reads it exactly.
	got_lattice := terrain_source_pool_sample(&pool, 2, 4, 2)
	lattice := field[2 * width + 4]
	testing.expectf(t, got_lattice == lattice, "lattice sample = %v want %v", got_lattice, lattice)
}

// Terrain-as-occludee runs against either the fresh prepass pyramid (tight test)
// or the end-of-frame pyramid from a matched viewpoint (conservative test). It must
// still be off for a camera cut, the CPU-visibility bridge, an uninitialized Hi-Z
// or occlusion disabled.
@(test)
terrain_hzb_gate_requires_matched_pyramid :: proc(t: ^testing.T) {
	base_ok := terrain_hzb_gate(
		occlusion_enabled = true,
		camera_valid      = true,
		env_enabled       = true,
		terrain_active    = true,
		cpu_visibility    = false,
		hiz_initialized   = true,
		camera_present    = true,
	)
	testing.expect(t, base_ok, "complete, matched pyramid must allow occlusion")
	// CPU visibility bridge -> disabled.
	testing.expect(t, !terrain_hzb_gate(true, true, true, true, true, true, true))
	// Hi-Z not initialized / no camera -> disabled.
	testing.expect(t, !terrain_hzb_gate(true, true, true, true, false, false, true))
	testing.expect(t, !terrain_hzb_gate(true, true, true, true, false, true, false))
	// Occlusion off / camera cut / env off / no terrain -> disabled.
	testing.expect(t, !terrain_hzb_gate(false, true, true, true, false, true, true))
	testing.expect(t, !terrain_hzb_gate(true, false, true, true, false, true, true))
	testing.expect(t, !terrain_hzb_gate(true, true, false, true, false, true, true))
	testing.expect(t, !terrain_hzb_gate(true, true, true, false, false, true, true))
}
