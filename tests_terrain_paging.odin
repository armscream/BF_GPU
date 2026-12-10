// Pins Stage 3's streaming half: the page height-block extraction that makes a
// page seam sample the neighbour's real heights, and the residency window that
// keeps the GPU page pool bounded while pages load and evict by camera interest.

package BF_GPU

import "core:math"
import "core:sync"
import "core:testing"
import Core "../../Core"

// The residency tests mutate package-global terrain state, so they must not run
// concurrently with each other under the parallel test runner.
@(private)
TEST_TERRAIN_PAGING_MUTEX: sync.Mutex

@(private)
testterrain_paging_reset :: proc() {
	TERRAIN_PAGE_SLOTS = {}
	TERRAIN_RESIDENCY_FRAME = 0
	TERRAIN_RESIDENCY_GENERATION = 0
	TERRAIN_PAGE_LAYOUT = 0
	TERRAIN_WINDOW_MIN_X = 0
	TERRAIN_WINDOW_MIN_Z = 0
	TERRAIN_WINDOW_MAX_X = 0
	TERRAIN_WINDOW_MAX_Z = 0
}

@(private)
testterrain_paging_desc :: proc(cells: u32, cell: f32) -> (
	desc: Core.Terrain_Mesh_Desc,
	heights: []f32,
	indices: []u32,
	chunks: []Core.Terrain_Mesh_Chunk,
) {
	width := int(cells) + 1
	heights = make([]f32, width * width)
	indices = make([]u32, 1)
	tile_axis := int((cells + u32(TERRAIN_TILE_CELLS) - 1) / u32(TERRAIN_TILE_CELLS))
	chunks = make([]Core.Terrain_Mesh_Chunk, tile_axis * tile_axis)
	desc = Core.Terrain_Mesh_Desc {
		heights      = raw_data(heights),
		height_width = u32(width),
		cell_size    = cell,
		indices      = raw_data(indices),
		index_count  = 1,
		chunks       = raw_data(chunks),
		chunk_count  = u32(len(chunks)),
		chunk_edge   = f32(TERRAIN_TILE_CELLS) * cell,
		lod_distance = 64,
		auto_lod     = true,
	}
	return
}

@(private)
testterrain_resident_count :: proc() -> int {
	n := 0
	for s in TERRAIN_PAGE_SLOTS {
		if s.valid do n += 1
	}
	return n
}

@(private)
testterrain_window_fully_resident :: proc() -> bool {
	for pz in TERRAIN_WINDOW_MIN_Z ..< TERRAIN_WINDOW_MAX_Z {
		for px in TERRAIN_WINDOW_MIN_X ..< TERRAIN_WINDOW_MAX_X {
			found := false
			for s in TERRAIN_PAGE_SLOTS {
				if s.valid && s.px == px && s.pz == pz {
					found = true
					break
				}
			}
			if !found do return false
		}
	}
	return true
}

// A page block carries a one-cell apron, so the sample and normal on one side of
// a page boundary match the other page exactly.
@(test)
terrain_page_seam_is_continuous :: proc(t: ^testing.T) {
	cells := TERRAIN_PAGE_CELLS * 2
	width := cells + 1
	h := make([]f32, width * width)
	defer delete(h)
	for z in 0 ..< width {
		for x in 0 ..< width {
			h[z * width + x] = f32(x) * 0.5 + f32(z) * 0.25 + f32((x * 7 + z * 3) % 11) * 0.1
		}
	}

	left := make([]f32, TERRAIN_PAGE_SAMPLES)
	defer delete(left)
	right := make([]f32, TERRAIN_PAGE_SAMPLES)
	defer delete(right)
	terrain_page_extract(h, width, cells, 0, 0, left)
	terrain_page_extract(h, width, cells, 1, 0, right)

	seam_gx := TERRAIN_PAGE_CELLS
	left_bx := -TERRAIN_PAGE_APRON
	right_bx := TERRAIN_PAGE_CELLS - TERRAIN_PAGE_APRON
	z0 := -TERRAIN_PAGE_APRON

	for gz in 0 ..= TERRAIN_PAGE_CELLS {
		lz := gz - z0
		llx := seam_gx - left_bx
		rlx := seam_gx - right_bx
		lh := left[lz * TERRAIN_PAGE_WIDTH + llx]
		rh := right[lz * TERRAIN_PAGE_WIDTH + rlx]
		testing.expectf(t, math.abs(lh - rh) < 1e-6, "row %d: height %.6f != %.6f", gz, lh, rh)

		ln := testterrain_normal(left, 0, TERRAIN_PAGE_WIDTH, 1.0, llx, lz)
		rn := testterrain_normal(right, 0, TERRAIN_PAGE_WIDTH, 1.0, rlx, lz)
		for k in 0 ..< 3 {
			testing.expectf(t, math.abs(ln[k] - rn[k]) < 1e-5, "row %d: normal %v != %v", gz, ln, rn)
		}
	}
}

// At the world edge the apron clamps to the edge sample, so the block is still
// self-contained and a page flush cannot expose a hole.
@(test)
terrain_page_apron_clamps_at_world_edge :: proc(t: ^testing.T) {
	cells := TERRAIN_PAGE_CELLS
	width := cells + 1
	h := make([]f32, width * width)
	defer delete(h)
	for z in 0 ..< width {
		for x in 0 ..< width {
			h[z * width + x] = f32(x) + f32(z) * 100
		}
	}
	block := make([]f32, TERRAIN_PAGE_SAMPLES)
	defer delete(block)
	terrain_page_extract(h, width, cells, 0, 0, block)

	// Block origin is (-1,-1); local (0,0) and (1,1) are the same world sample.
	testing.expect_value(t, block[0], f32(0))
	testing.expect_value(t, block[1], f32(0))
	testing.expect_value(t, block[TERRAIN_PAGE_WIDTH], f32(0))
	testing.expect_value(t, block[TERRAIN_PAGE_WIDTH + 1], f32(0))

	// The far edge: local index page_cells+1 is the last sample, and the apron one
	// past it duplicates it.
	last := TERRAIN_PAGE_CELLS + TERRAIN_PAGE_APRON
	testing.expect_value(
		t, block[last * TERRAIN_PAGE_WIDTH + last],
		f32(cells) + f32(cells) * 100,
	)
	testing.expect_value(
		t, block[last * TERRAIN_PAGE_WIDTH + last + 1],
		f32(cells) + f32(cells) * 100,
	)
}

// The residency window follows the camera but never exceeds the page pool, and a
// page that leaves the window evicts after its grace period.
@(test)
terrain_residency_window_is_bounded_and_evicts :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()
	// Twenty pages per axis is wider than the 16-page window, so the window slides.
	cells := u32(TERRAIN_PAGE_CELLS) * 20
	desc, heights, indices, chunks := testterrain_paging_desc(cells, 1)
	defer delete(heights)
	defer delete(indices)
	defer delete(chunks)
	testterrain_paging_reset()

	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")

	// Eye at the centre of page (0,0): the window is the first 16x16 pages.
	terrain_mesh_update_residency(64, 64, 0, true)
	testing.expect_value(t, TERRAIN_WINDOW_MIN_X, i32(0))
	testing.expect_value(t, TERRAIN_WINDOW_MAX_X, i32(TERRAIN_RESIDENT_PAGE_AXIS))
	testing.expect(t, testterrain_window_fully_resident(), "window resident")
	testing.expect_value(
		t, testterrain_resident_count(),
		TERRAIN_RESIDENT_PAGE_WINDOW,
	)
	generation := TERRAIN_RESIDENCY_GENERATION
	testing.expect(t, generation > 0, "residency changed")

	// Eye at the centre of page (19,19): the window clamps to pages 4..20 and the
	// pool stays bounded while the far corner loads.
	eye := f32(19 * TERRAIN_PAGE_CELLS + TERRAIN_PAGE_CELLS / 2)
	for _ in 0 ..< 40 {
		terrain_mesh_update_residency(eye, eye, 0, true)
		testing.expect(
			t,
			testterrain_resident_count() <= TERRAIN_RESIDENT_PAGE_CAP,
			"page pool bounded",
		)
	}
	testing.expect_value(t, TERRAIN_WINDOW_MIN_X, i32(4))
	testing.expect_value(t, TERRAIN_WINDOW_MAX_X, i32(20))
	testing.expect(t, testterrain_window_fully_resident(), "far window resident")
	testing.expect(t, TERRAIN_RESIDENCY_GENERATION > generation, "window moved")

	// After the grace window only the desired pages remain.
	testing.expect_value(t, testterrain_resident_count(), TERRAIN_RESIDENT_PAGE_WINDOW)

	// Moving back loads the near window again from the authored source.
	for _ in 0 ..< 40 {
		terrain_mesh_update_residency(64, 64, 0, true)
	}
	testing.expect_value(t, TERRAIN_WINDOW_MIN_X, i32(0))
	testing.expect(t, testterrain_window_fully_resident(), "near window resident")
	testing.expect_value(t, testterrain_resident_count(), TERRAIN_RESIDENT_PAGE_WINDOW)
}

// The runtime view-distance setting sizes the resident window: a short view
// loads a smaller block, and disabling the distance cull keeps the full block.
@(test)
terrain_residency_follows_view_distance :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()
	cells := u32(TERRAIN_PAGE_CELLS) * 20
	desc, heights, indices, chunks := testterrain_paging_desc(cells, 1)
	defer delete(heights)
	defer delete(indices)
	defer delete(chunks)
	testterrain_paging_reset()

	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")

	// page_world is TERRAIN_PAGE_CELLS metres here, so 64 m fits inside one page
	// of margin: the window stays at the 4-page minimum block.
	for _ in 0 ..< 40 do terrain_mesh_update_residency(64, 64, 64, true)
	testing.expect_value(
		t, TERRAIN_WINDOW_MAX_X - TERRAIN_WINDOW_MIN_X, i32(4),
	)
	testing.expect(t, testterrain_window_fully_resident(), "small window resident")
	testing.expect_value(t, testterrain_resident_count(), 16)

	// A view distance that needs more than the cap restores the full block.
	for _ in 0 ..< 40 do terrain_mesh_update_residency(64, 64, 1_024, true)
	testing.expect_value(
		t, TERRAIN_WINDOW_MAX_X - TERRAIN_WINDOW_MIN_X, i32(TERRAIN_RESIDENT_PAGE_AXIS),
	)
	testing.expect(t, testterrain_window_fully_resident(), "full window resident")

	// A disabled distance cull (<= 0) keeps the full block, matching the old
	// fixed-window behaviour.
	for _ in 0 ..< 40 do terrain_mesh_update_residency(64, 64, 0, true)
	testing.expect_value(
		t, TERRAIN_WINDOW_MAX_X - TERRAIN_WINDOW_MIN_X, i32(TERRAIN_RESIDENT_PAGE_AXIS),
	)
}

// A 10 km world far wider than the resident window streams as the camera walks:
// the window follows, the pool stays bounded, and the visible block stays
// fully resident at every step. This exercises residency/eviction, not the GPU
// draw, so it is the headless half of the Stage 3 walk test.
@(test)
terrain_streaming_walks_ten_kilometres :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()
	// 2560 cells at 5 m = 12.8 km on a side; 40 tiles, 20 pages per axis, so
	// the 16-page window only ever holds part of the world.
	cells := u32(2560)
	desc, heights, indices, chunks := testterrain_paging_desc(cells, 5)
	defer delete(heights)
	defer delete(indices)
	defer delete(chunks)
	testterrain_paging_reset()

	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")

	span := f32(cells) * f32(desc.cell_size)
	for step in 0 ..= 64 {
		eye := span * f32(step) / 64.0
		terrain_mesh_update_residency(eye, eye, 0, true)
		count := testterrain_resident_count()
		testing.expect(t, count <= TERRAIN_RESIDENT_PAGE_CAP, "resident pool bounded")
		// The resident pages' tile descriptors must also fit the GPU chunk budget;
		// this is what keeps the 10 km draw bounded without a far tier.
		testing.expect(
			t,
			count * TERRAIN_PAGE_TILES * TERRAIN_PAGE_TILES <= TERRAIN_CHUNK_CAP,
			"chunk budget bounded across the walk",
		)
		testing.expect(t, testterrain_window_fully_resident(), "window resident across the walk")
	}
}

// The per-page content hash is what lets a stroke skip unchanged pages: an
// interior edit moves only its page, an edit on a page boundary moves both
// neighbours because the apron samples are shared.
@(test)
terrain_page_hash_tracks_changed_page :: proc(t: ^testing.T) {
	cells := TERRAIN_PAGE_CELLS * 2
	width := cells + 1
	h := make([]f32, width * width)
	defer delete(h)
	for z in 0 ..< width {
		for x in 0 ..< width {
			h[z * width + x] = f32(x) * 0.5 + f32(z) * 0.25
		}
	}

	h00 := terrain_page_hash(h, width, cells, 0, 0)
	h10 := terrain_page_hash(h, width, cells, 1, 0)

	// Interior of page 0: page 1's block only reaches one apron cell in.
	hidx := (TERRAIN_PAGE_CELLS / 2) * width + TERRAIN_PAGE_CELLS / 2
	h[hidx] += 10
	testing.expect(t, terrain_page_hash(h, width, cells, 0, 0) != h00, "page 0 hash moved")
	testing.expect(t, terrain_page_hash(h, width, cells, 1, 0) == h10, "page 1 hash unchanged")

	// The shared boundary sample is in both blocks' aprons, so it dirties both.
	seam := (TERRAIN_PAGE_CELLS / 2) * width + TERRAIN_PAGE_CELLS
	after0 := terrain_page_hash(h, width, cells, 0, 0)
	after1 := terrain_page_hash(h, width, cells, 1, 0)
	h[seam] -= 3
	testing.expect(t, terrain_page_hash(h, width, cells, 0, 0) != after0, "left page dirtied by seam")
	testing.expect(t, terrain_page_hash(h, width, cells, 1, 0) != after1, "right page dirtied by seam")
}

// The page-inspector snapshot reports the live residency the editor readout uses:
// resident pages, follow-window extent, published tile count and the bounded page
// memory, all derived from state the streamer already maintains.
@(test)
terrain_stats_reports_residency :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()
	// Twenty pages per axis so the 16-page window is fully inside the world.
	cells := u32(TERRAIN_PAGE_CELLS) * 20
	desc, heights, indices, chunks := testterrain_paging_desc(cells, 1)
	defer delete(heights)
	defer delete(indices)
	defer delete(chunks)
	testterrain_paging_reset()

	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")
	terrain_mesh_update_residency(64, 64, 0, true)

	stats: Core.Terrain_Stats
	terrain_mesh_stats(&stats)
	testing.expect_value(t, stats.resident_pages, u32(TERRAIN_RESIDENT_PAGE_WINDOW))
	testing.expect_value(t, stats.page_cap, u32(TERRAIN_RESIDENT_PAGE_CAP))
	testing.expect_value(t, stats.window_pages_x, u32(TERRAIN_RESIDENT_PAGE_AXIS))
	testing.expect_value(t, stats.window_pages_z, u32(TERRAIN_RESIDENT_PAGE_AXIS))
	testing.expect_value(t, stats.world_chunks, u32(len(chunks)))
	testing.expect_value(t, stats.lod_count, u32(Core.TERRAIN_MESH_LOD_COUNT))
	testing.expect_value(t, stats.page_bytes, u64(TERRAIN_PAGE_SAMPLES * size_of(f32)))
	testing.expect_value(
		t, stats.resident_bytes, stats.page_bytes * u64(TERRAIN_RESIDENT_PAGE_WINDOW),
	)
}

// A far page's coarse block samples the authored heights every TERRAIN_FAR_STEP
// cells with a one-sample apron, and the shader's stride-aware lookup (page base
// absolute, morph.z the sample stride) lands on those samples.
@(test)
terrain_far_page_extract_and_stride :: proc(t: ^testing.T) {
	cells := TERRAIN_FAR_PAGE_CELLS * 2
	width := cells + 1
	h := make([]f32, width * width)
	defer delete(h)
	for z in 0 ..< width {
		for x in 0 ..< width {
			h[z * width + x] = f32(x) + f32(z) * 1000.0
		}
	}

	block := make([]f32, TERRAIN_FAR_SAMPLES)
	defer delete(block)
	terrain_far_page_extract(h, width, cells, 1, 1, block)

	block_x0 := TERRAIN_FAR_PAGE_CELLS - TERRAIN_FAR_STEP
	block_z0 := TERRAIN_FAR_PAGE_CELLS - TERRAIN_FAR_STEP
	for lz in 0 ..< TERRAIN_FAR_WIDTH {
		for lx in 0 ..< TERRAIN_FAR_WIDTH {
			gx := clamp(block_x0 + lx * TERRAIN_FAR_STEP, 0, cells)
			gz := clamp(block_z0 + lz * TERRAIN_FAR_STEP, 0, cells)
			testing.expectf(
				t,
				block[lz * TERRAIN_FAR_WIDTH + lx] == h[gz * width + gx],
				"far sample (%d,%d)", lx, lz,
			)
		}
	}

	// A far node whose grid origin is the page origin (cell 1024,1024) and whose
	// stride is 16 lands its (i=0,j=0) vertex at world cell (1024,1024), i.e. block
	// index (1,1). Node.page[0] is the absolute pool base (0 = block start).
	node := Terrain_Node {
		gp    = {f32(TERRAIN_FAR_PAGE_CELLS), f32(TERRAIN_FAR_PAGE_CELLS), f32(TERRAIN_FAR_PAGE_CELLS), f32(TERRAIN_FAR_PAGE_CELLS)},
		grid  = {f32(TERRAIN_FAR_STEP), f32(TERRAIN_FAR_SEGMENTS + 1), f32(TERRAIN_FAR_SEGMENTS + 1), 0},
		morph = {0, 1e30, f32(TERRAIN_FAR_STEP), 0},
		page  = {0, f32(block_x0), f32(block_z0), f32(TERRAIN_FAR_WIDTH)},
	}
	p00 := testterrain_vertex(node, block, TERRAIN_FAR_WIDTH, 1.0, {0, 0}, {0, 1e9, 0}, 0)
	expect_y := f32(TERRAIN_FAR_PAGE_CELLS) + f32(TERRAIN_FAR_PAGE_CELLS) * 1000.0
	testing.expectf(t, math.abs(p00[1] - expect_y) < 1e-3, "far corner height %v != %v", p00[1], expect_y)
	testing.expectf(
		t,
		math.abs(p00[0] - f32(TERRAIN_FAR_PAGE_CELLS)) < 1e-3 &&
		math.abs(p00[2] - f32(TERRAIN_FAR_PAGE_CELLS)) < 1e-3,
		"far corner xz %v", p00,
	)
}
