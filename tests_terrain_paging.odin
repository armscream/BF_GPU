// Pins Stage 3's streaming half: the page height-block extraction that makes a
// page seam sample the neighbour's real heights, and the residency window that
// keeps the GPU page pool bounded while pages load and evict by camera interest.

package BF_GPU

import "core:math"
import "core:testing"
import Core "../../Core"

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
	// Ten pages per axis is wider than the 8-page window, so the window slides.
	cells := u32(TERRAIN_PAGE_CELLS) * 10
	desc, heights, indices, chunks := testterrain_paging_desc(cells, 1)
	defer delete(heights)
	defer delete(indices)
	defer delete(chunks)
	defer terrain_mesh_clear()
	testterrain_paging_reset()

	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")

	// Eye at the centre of page (0,0): the window is the first 8x8 pages.
	terrain_mesh_update_residency(64, 64, true)
	testing.expect_value(t, TERRAIN_WINDOW_MIN_X, i32(0))
	testing.expect_value(t, TERRAIN_WINDOW_MAX_X, i32(TERRAIN_RESIDENT_PAGE_AXIS))
	testing.expect(t, testterrain_window_fully_resident(), "window resident")
	testing.expect_value(
		t, testterrain_resident_count(),
		TERRAIN_RESIDENT_PAGE_WINDOW,
	)
	generation := TERRAIN_RESIDENCY_GENERATION
	testing.expect(t, generation > 0, "residency changed")

	// Eye at the centre of page (9,9): the window clamps to pages 2..10 and the
	// pool stays bounded while the far corner loads.
	eye := f32(9 * TERRAIN_PAGE_CELLS + TERRAIN_PAGE_CELLS / 2)
	for _ in 0 ..< 40 {
		terrain_mesh_update_residency(eye, eye, true)
		testing.expect(
			t,
			testterrain_resident_count() <= TERRAIN_RESIDENT_PAGE_CAP,
			"page pool bounded",
		)
	}
	testing.expect_value(t, TERRAIN_WINDOW_MIN_X, i32(2))
	testing.expect_value(t, TERRAIN_WINDOW_MAX_X, i32(10))
	testing.expect(t, testterrain_window_fully_resident(), "far window resident")
	testing.expect(t, TERRAIN_RESIDENCY_GENERATION > generation, "window moved")

	// After the grace window only the desired pages remain.
	testing.expect_value(t, testterrain_resident_count(), TERRAIN_RESIDENT_PAGE_WINDOW)

	// Moving back loads the near window again from the authored source.
	for _ in 0 ..< 40 {
		terrain_mesh_update_residency(64, 64, true)
	}
	testing.expect_value(t, TERRAIN_WINDOW_MIN_X, i32(0))
	testing.expect(t, testterrain_window_fully_resident(), "near window resident")
	testing.expect_value(t, testterrain_resident_count(), TERRAIN_RESIDENT_PAGE_WINDOW)
}
