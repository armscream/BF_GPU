// Pins the GPU terrain surface math: the per-chunk grid-coordinate derivation and
// the *static* seam weld. The geometry is world-fixed - there is no eye-distance
// morph, so a chunk never moves as the camera moves; it only switches LOD by
// distance. Cross-LOD seams close because a chunk whose neighbour across an edge is
// coarser drops that edge's height onto the coarser lattice (a pure function of
// world position), so the fine edge lies exactly on the coarse neighbour's edge.

package BF_GPU

import "core:math"
import "core:testing"

// A subdivide ratio large enough that every vertex stays inside the subdivision
// distance (k = 0), so the pure-geometry assertions below see no morph.
@(private)
TESTTERRAIN_NO_MORPH :: f32(1000)

@(private)
testterrain_height :: proc(h: []f32, base, width, lx, lz: int, rx := 0, rz := 0) -> f32 {
	x := terrain_ring_index(lx, rx, width)
	z := terrain_ring_index(lz, rz, width)
	return h[base + z * width + x]
}

// testterrain_grid decodes a vertex index into the chunk's world cell coordinate.
@(private)
testterrain_grid :: proc(node: Terrain_Node, vid: u32) -> (gx, gz: f32) {
	cols := max(int(node.grid[1]), 1)
	rows := max(int(node.grid[2]), 1)
	i := int(vid) % cols
	j := min(int(vid) / cols, rows - 1)
	step := max(node.grid[0], 1)
	gx = node.gp[0] + min(f32(i) * step, node.gp[2])
	gz = node.gp[1] + min(f32(j) * step, node.gp[3])
	return
}

// Planar distance (cells) from the eye (cells) to a vertex (cells). Mirrors
// Terrain.vert's vertex_dist_cells.
@(private)
testterrain_vertex_dist :: proc(eye_cell: [2]f32, gx, gz: f32) -> f32 {
	dx := gx - eye_cell[0]
	dz := gz - eye_cell[1]
	return math.sqrt(dx * dx + dz * dz)
}

// Mirrors Terrain.vert's morph_weight.
@(private)
testterrain_morph_weight :: proc(dist_cells, extent_cells, subdivide: f32) -> f32 {
	if subdivide <= 0 do return 0
	subdist := subdivide * max(extent_cells, 1)
	return clamp((dist_cells - subdist) / subdist, 0, 1)
}

// Mirrors Terrain.vert's sample_lattice_bilinear: a bilinear sample of the height
// field on a lattice of `spacing` world cells.
@(private)
testterrain_lattice_bilinear :: proc(
	h: []f32, base, width, bx, bz, hstep: int, gx, gz, spacing: f32, rx := 0, rz := 0,
) -> f32 {
	x0 := math.floor(gx / spacing) * spacing
	z0 := math.floor(gz / spacing) * spacing
	tx := (gx - x0) / spacing
	tz := (gz - z0) / spacing
	lx0 := (int(x0) - bx) / hstep
	lz0 := (int(z0) - bz) / hstep
	lx1 := (int(x0 + spacing) - bx) / hstep
	lz1 := (int(z0 + spacing) - bz) / hstep
	h00 := testterrain_height(h, base, width, lx0, lz0, rx, rz)
	h10 := testterrain_height(h, base, width, lx1, lz0, rx, rz)
	h01 := testterrain_height(h, base, width, lx0, lz1, rx, rz)
	h11 := testterrain_height(h, base, width, lx1, lz1, rx, rz)
	a := h00 + (h10 - h00) * tx
	b := h01 + (h11 - h01) * tx
	return a + (b - a) * tz
}

// Mirrors Terrain.vert's coarse_vertex_y: a coarse neighbour's rendered (morphed)
// lattice vertex at (ex, ez).
@(private)
testterrain_coarse_vertex_y :: proc(
	h: []f32, base, width, bx, bz, hstep: int,
	ex, ez, cs, coarse_extent: f32, eye_cell: [2]f32, subdivide: f32, rx := 0, rz := 0,
) -> f32 {
	raw := testterrain_height(h, base, width, (int(ex) - bx) / hstep, (int(ez) - bz) / hstep, rx, rz)
	k := testterrain_morph_weight(testterrain_vertex_dist(eye_cell, ex, ez), coarse_extent, subdivide)
	parent := testterrain_lattice_bilinear(h, base, width, bx, bz, hstep, ex, ez, 2 * cs, rx, rz)
	return raw + (parent - raw) * k
}

// Mirrors Terrain.vert's weld_edge_x (morph-aware): the coarse neighbour's
// rendered edge along Z at a fixed world X.
@(private)
testterrain_weld_x :: proc(
	h: []f32, base, width, bx, bz, hstep: int,
	edgeX, alongZ, cs, coarse_extent: f32, eye_cell: [2]f32, subdivide: f32, rx := 0, rz := 0,
) -> f32 {
	z0 := math.floor(alongZ / cs) * cs
	z1 := z0 + cs
	h0 := testterrain_coarse_vertex_y(h, base, width, bx, bz, hstep, edgeX, z0, cs, coarse_extent, eye_cell, subdivide, rx, rz)
	h1 := testterrain_coarse_vertex_y(h, base, width, bx, bz, hstep, edgeX, z1, cs, coarse_extent, eye_cell, subdivide, rx, rz)
	return h0 + (h1 - h0) * ((alongZ - z0) / cs)
}

// Mirrors Terrain.vert's weld_edge_z (morph-aware).
@(private)
testterrain_weld_z :: proc(
	h: []f32, base, width, bx, bz, hstep: int,
	alongX, edgeZ, cs, coarse_extent: f32, eye_cell: [2]f32, subdivide: f32, rx := 0, rz := 0,
) -> f32 {
	x0 := math.floor(alongX / cs) * cs
	x1 := x0 + cs
	h0 := testterrain_coarse_vertex_y(h, base, width, bx, bz, hstep, x0, edgeZ, cs, coarse_extent, eye_cell, subdivide, rx, rz)
	h1 := testterrain_coarse_vertex_y(h, base, width, bx, bz, hstep, x1, edgeZ, cs, coarse_extent, eye_cell, subdivide, rx, rz)
	return h0 + (h1 - h0) * ((alongX - x0) / cs)
}

// Mirrors Terrain.vert's coarse_rendered_edge: the coarse neighbour's rendered
// latch height including its own perpendicular corner weld near its ends.
@(private)
testterrain_coarse_rendered_edge :: proc(
	h: []f32, base, width, bx, bz, hstep: int,
	edge_coord, along, midpoint_along, cs: f32, meta: u32, vertical: bool,
	eye_cell: [2]f32, subdivide: f32, rx := 0, rz := 0,
) -> f32 {
	base_y: f32
	if vertical {
		base_y = testterrain_weld_x(h, base, width, bx, bz, hstep, edge_coord, along, cs, cs * f32(TERRAIN_CHUNK_QUADS), eye_cell, subdivide, rx, rz)
	} else {
		base_y = testterrain_weld_z(h, base, width, bx, bz, hstep, along, edge_coord, cs, cs * f32(TERRAIN_CHUNK_QUADS), eye_cell, subdivide, rx, rz)
	}
	side_c := cs * f32(TERRAIN_CHUNK_QUADS)
	origin_c := math.floor(midpoint_along / side_c) * side_c
	neg_b := meta & 0xFF
	pos_b := (meta >> 8) & 0xFF
	neg_lvl := neg_b & 0xF
	neg_term := (neg_b >> 4) & 0xF
	pos_lvl := pos_b & 0xF
	pos_term := (pos_b >> 4) & 0xF
	cw: [2]f32
	ccs: [2]f32
	chh: [2]f32
	nc := 0
	if neg_lvl > 0 {
		d := f32(u32(1) << neg_lvl)
		w := abs(along - origin_c) <= 1e-3 ? f32(1) : f32(0)
		if w > 0 {
			tl := max(neg_term, neg_lvl)
			ts := f32(u32(1) << tl)
			ex := vertical ? edge_coord : origin_c
			ez := vertical ? origin_c : edge_coord
			cw[nc] = w; ccs[nc] = d
			chh[nc] = testterrain_coarse_vertex_y(h, base, width, bx, bz, hstep, ex, ez, ts, ts * f32(TERRAIN_CHUNK_QUADS), eye_cell, subdivide, rx, rz)
			nc += 1
		}
	}
	if pos_lvl > 0 {
		d := f32(u32(1) << pos_lvl)
		w := abs(along - (origin_c + side_c)) <= 1e-3 ? f32(1) : f32(0)
		if w > 0 {
			tl := max(pos_term, pos_lvl)
			ts := f32(u32(1) << tl)
			corner_along := origin_c + side_c
			ex := vertical ? edge_coord : corner_along
			ez := vertical ? corner_along : edge_coord
			cw[nc] = w; ccs[nc] = d
			chh[nc] = testterrain_coarse_vertex_y(h, base, width, bx, bz, hstep, ex, ez, ts, ts * f32(TERRAIN_CHUNK_QUADS), eye_cell, subdivide, rx, rz)
			nc += 1
		}
	}
	if nc > 0 {
		pi := 0
		for i in 1 ..< nc {
			if cw[i] > cw[pi] + 1e-6 || (abs(cw[i] - cw[pi]) <= 1e-6 && ccs[i] < ccs[pi]) { pi = i }
		}
		si := -1
		for i in 0 ..< nc {
			if i == pi || ccs[i] <= ccs[pi] do continue
			if si < 0 || ccs[i] > ccs[si] || (ccs[i] == ccs[si] && cw[i] > cw[si]) { si = i }
		}
		target := chh[pi]
		if si >= 0 { target = chh[pi] + (chh[si] - chh[pi]) * cw[si] }
		base_y = base_y + (target - base_y) * cw[pi]
	}
	return base_y
}

// testterrain_vertex mirrors Terrain.vert's grid decode + height-only geomorph +
// morph-aware seam weld. `eye` is the world-space (metres) planar camera, `origin`
// the world-space mesh origin and `cell` the cell size; `lod_subdivide` is the
// quadtree ratio the build used. A per-vertex weight makes the morph a pure
// function of the shared vertex position, so same-level chunks agree exactly.
@(private)
testterrain_vertex :: proc(
	node: Terrain_Node,
	h: []f32,
	width: int,
	cell: f32,
	origin: [2]f32,
	eye: [2]f32,
	lod_subdivide: f32,
	vid: u32,
) -> [3]f32 {
	gx_raw, gz_raw := testterrain_grid(node, vid)
	base := int(node.page[0])
	bx := int(node.page[1])
	bz := int(node.page[2])
	hstep := max(int(node.grid[0]), 1)
	step := max(node.grid[0], 1)
	// grid[3] packs the block's physical ring offsets: ring_x + ring_z * width.
	ring_packed := int(node.grid[3])
	rz := ring_packed / max(width, 1)
	rx := ring_packed - rz * max(width, 1)

	eye_cell := [2]f32{(eye[0] - origin[0]) / cell, (eye[1] - origin[1]) / cell}

	// Morph-aware seam weld. node.morph holds the coarser-neighbour step (world
	// cells) per edge: -X, +X, -Z, +Z; 0 = none. A welded boundary vertex snaps
	// tangentially onto the coarse neighbour's lattice so both sides rasterize the
	// same edge segments.
	wnx, wpx, wnz, wpz := node.morph[0], node.morph[1], node.morph[2], node.morph[3]
	gx, gz := gx_raw, gz_raw
	cols := max(int(node.grid[1]), 1)
	rows := max(int(node.grid[2]), 1)
	i := int(vid) % cols
	j := min(int(vid) / cols, rows - 1)
	if wnx > 0 && i == 0 { gz = math.floor(gz / wnx + 0.5) * wnx }
	if wpx > 0 && i == cols - 1 { gz = math.floor(gz / wpx + 0.5) * wpx }
	if wnz > 0 && j == 0 { gx = math.floor(gx / wnz + 0.5) * wnz }
	if wpz > 0 && j == rows - 1 { gx = math.floor(gx / wpz + 0.5) * wpz }

	lx := (int(gx) - bx) / hstep
	lz := (int(gz) - bz) / hstep
	y_fine := testterrain_height(h, base, width, lx, lz, rx, rz)

	// Height-only geomorph: ease toward the parent lattice by the per-vertex weight.
	// The leaf extent is always TERRAIN_CHUNK_QUADS * step, even for a split
	// sub-chunk whose own extent is smaller.
	y := y_fine
	k_own := testterrain_morph_weight(testterrain_vertex_dist(eye_cell, gx, gz), step * f32(TERRAIN_CHUNK_QUADS), lod_subdivide)
	if k_own > 0 {
		y_parent := testterrain_lattice_bilinear(h, base, width, bx, bz, hstep, gx, gz, 2 * step, rx, rz)
		y = y_fine + (y_parent - y_fine) * k_own
	}

	if wnx > 0 || wpx > 0 || wnz > 0 || wpz > 0 {
		q := f32(TERRAIN_CHUNK_QUADS)
		dnx := gx_raw - node.gp[0]
		dpx := (node.gp[0] + node.gp[2]) - gx_raw
		dnz := gz_raw - node.gp[1]
		dpz := (node.gp[1] + node.gp[3]) - gz_raw
		on_xn := i == 0
		on_xp := i == cols - 1
		on_zn := j == 0
		on_zp := j == rows - 1
		on_boundary := on_xn || on_xp || on_zn || on_zp

		cw: [4]f32
		ccs: [4]f32
		chh: [4]f32
		nc := 0
		meta: [4]u32
		for k in 0 ..< 4 { meta[k] = u32(node.weld[k] + 0.5) }
		if wnx > 0 && (on_xn || !on_boundary) {
			w := clamp(1 - dnx / wnx, 0, 1)
			if w > 0 {
				cw[nc] = w; ccs[nc] = wnx
				chh[nc] = testterrain_coarse_rendered_edge(h, base, width, bx, bz, hstep,
				    node.gp[0], gz, node.gp[1] + node.gp[3] * 0.5, wnx, meta[0], true, eye_cell, lod_subdivide, rx, rz)
				nc += 1
			}
		}
		if wpx > 0 && (on_xp || !on_boundary) {
			w := clamp(1 - dpx / wpx, 0, 1)
			if w > 0 {
				cw[nc] = w; ccs[nc] = wpx
				chh[nc] = testterrain_coarse_rendered_edge(h, base, width, bx, bz, hstep,
				    node.gp[0] + node.gp[2], gz, node.gp[1] + node.gp[3] * 0.5, wpx, meta[1], true, eye_cell, lod_subdivide, rx, rz)
				nc += 1
			}
		}
		if wnz > 0 && (on_zn || !on_boundary) {
			w := clamp(1 - dnz / wnz, 0, 1)
			if w > 0 {
				cw[nc] = w; ccs[nc] = wnz
				chh[nc] = testterrain_coarse_rendered_edge(h, base, width, bx, bz, hstep,
				    node.gp[1], gx, node.gp[0] + node.gp[2] * 0.5, wnz, meta[2], false, eye_cell, lod_subdivide, rx, rz)
				nc += 1
			}
		}
		if wpz > 0 && (on_zp || !on_boundary) {
			w := clamp(1 - dpz / wpz, 0, 1)
			if w > 0 {
				cw[nc] = w; ccs[nc] = wpz
				chh[nc] = testterrain_coarse_rendered_edge(h, base, width, bx, bz, hstep,
				    node.gp[1] + node.gp[3], gx, node.gp[0] + node.gp[2] * 0.5, wpz, meta[3], false, eye_cell, lod_subdivide, rx, rz)
				nc += 1
			}
		}

		if nc > 0 {
			pi := 0
			for i in 1 ..< nc {
				if cw[i] > cw[pi] + 1e-6 || (abs(cw[i] - cw[pi]) <= 1e-6 && ccs[i] < ccs[pi]) { pi = i }
			}
			pw := cw[pi]
			target := chh[pi]
			y = y + (target - y) * pw
		}
	}
	return [3]f32{origin[0] + gx * cell, y, origin[1] + gz * cell}
}

@(private)
testterrain_normal :: proc(h: []f32, base, width: int, cell: f32, lx, lz, stride: int, rx := 0, rz := 0) -> [3]f32 {
	s := max(stride, 1)
	hl := testterrain_height(h, base, width, lx - s, lz, rx, rz)
	hr := testterrain_height(h, base, width, lx + s, lz, rx, rz)
	hd := testterrain_height(h, base, width, lx, lz - s, rx, rz)
	hu := testterrain_height(h, base, width, lx, lz + s, rx, rz)
	inv := 1.0 / max(2.0 * cell * f32(s), 1e-6)
	n := [3]f32{(hl - hr) * inv, 1.0, (hd - hu) * inv}
	l := math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
	if l > 1e-8 do n = {n[0] / l, n[1] / l, n[2] / l}
	return n
}

// testterrain_vid_at maps a node-local world cell to its vertex index.
@(private)
testterrain_vid_at :: proc(node: Terrain_Node, gx, gz: f32) -> u32 {
	step := max(node.grid[0], 1)
	cols := max(int(node.grid[1]), 1)
	i := int(math.floor((gx - node.gp[0]) / step + 0.5))
	j := int(math.floor((gz - node.gp[1]) / step + 0.5))
	return u32(j * cols + i)
}

@(test)
terrain_node_grid_coordinate_decodes_index :: proc(t: ^testing.T) {
	node := Terrain_Node {
		gp    = {0, 0, 16, 16},
		grid  = {1, 17, 17, 0},
		morph = {0, 0, 0, 0}, // no weld
	}
	h := make([]f32, 17 * 17)
	defer delete(h)
	origin := [2]f32{10, 20}

	// (i=0,j=0) is the chunk corner; (i=16,j=0) its +X edge; (i=0,j=16) +Z.
	p00 := testterrain_vertex(node, h, 17, 1.0, origin, {0, 0}, TESTTERRAIN_NO_MORPH, 0)
	p10 := testterrain_vertex(node, h, 17, 1.0, origin, {0, 0}, TESTTERRAIN_NO_MORPH, 16)
	p01 := testterrain_vertex(node, h, 17, 1.0, origin, {0, 0}, TESTTERRAIN_NO_MORPH, u32(16 * 17))
	testing.expect_value(t, p00, ([3]f32{10, 0, 20}))
	testing.expect_value(t, p10, ([3]f32{26, 0, 20}))
	testing.expect_value(t, p01, ([3]f32{10, 0, 36}))
}

// A chunk whose +X neighbour is coarser (step 2) welds its +X edge onto the coarse
// lattice: an odd boundary vertex snaps tangentially onto the neighbouring coarse
// vertex and takes its height. Interior and even-lattice vertices are unaffected.
// Nothing here depends on the camera.
@(test)
terrain_edge_weld_snaps_to_coarse_lattice :: proc(t: ^testing.T) {
	width := 17
	h := make([]f32, width * width)
	defer delete(h)
	// x*5 + z*z is quadratic in z, so a coarse linear interp differs at odd z.
	for z in 0 ..< width {
		for x in 0 ..< width do h[z * width + x] = f32(x * 5 + z * z)
	}
	origin := [2]f32{0, 0}
	node := Terrain_Node {
		gp    = {0, 0, 16, 16},
		grid  = {1, 17, 17, 0},
		page  = {0, 0, 0, 17},
		morph = {0, 2, 0, 0}, // +X welded to a step-2 (coarser) neighbour
	}

	// +X edge, odd z = 15 snaps to the coarse lattice point z = 16 (h=336).
	odd := testterrain_vertex(node, h, width, 1.0, origin, {0, 0}, TESTTERRAIN_NO_MORPH, u32(15 * 17 + 16))
	testing.expect_value(t, odd, ([3]f32{16, 336, 16}))

	// +X edge, even z = 14 is already a coarse vertex: unchanged (h=276).
	even := testterrain_vertex(node, h, width, 1.0, origin, {0, 0}, TESTTERRAIN_NO_MORPH, u32(14 * 17 + 16))
	testing.expect_value(t, even, ([3]f32{16, 276, 14}))

	// Interior vertex: outside the one-coarse-cell band, keeps its fine height.
	interior := testterrain_vertex(node, h, width, 1.0, origin, {0, 0}, TESTTERRAIN_NO_MORPH, u32(8 * 17 + 8))
	testing.expect_value(t, interior, ([3]f32{8, 104, 8}))
}

// With no coarser neighbour the geometry is exactly the fine lattice - no weld.
@(test)
terrain_no_weld_keeps_fine :: proc(t: ^testing.T) {
	width := 17
	h := make([]f32, width * width)
	defer delete(h)
	for z in 0 ..< width {
		for x in 0 ..< width do h[z * width + x] = f32(x * 2 + z * 3)
	}
	node := Terrain_Node {
		gp    = {0, 0, 16, 16},
		grid  = {1, 17, 17, 0},
		page  = {0, 0, 0, 17},
		morph = {0, 0, 0, 0},
	}
	p := testterrain_vertex(node, h, width, 1.0, {0, 0}, {0, 0}, TESTTERRAIN_NO_MORPH, u32(7 * 17 + 7))
	testing.expect_value(t, p, ([3]f32{7, 35, 7}))
}

// Two same-level chunks sharing a world vertex place it identically (both are on
// the same fine lattice, neither welds).
@(test)
terrain_same_level_seam_shared :: proc(t: ^testing.T) {
	width := 17
	h := make([]f32, width * width)
	defer delete(h)
	for z in 0 ..< width {
		for x in 0 ..< width do h[z * width + x] = f32(x * 2 + z * 3)
	}
	origin := [2]f32{0, 0}
	page := [4]f32{0, 0, 0, 17}
	left := Terrain_Node { gp = {0, 0, 16, 16},  grid = {1, 17, 17, 0}, morph = {0, 0, 0, 0}, page = page }
	right := Terrain_Node { gp = {16, 0, 16, 16}, grid = {1, 17, 17, 0}, morph = {0, 0, 0, 0}, page = page }
	for row in 0 ..< 17 {
		a := testterrain_vertex(left, h, width, 1, origin, {16, 8}, 0.35, u32(row * 17 + 16))
		b := testterrain_vertex(right, h, width, 1, origin, {16, 8}, 0.35, u32(row * 17 + 0))
		testing.expectf(
			t,
			math.abs(a[0] - b[0]) < 1e-4 && math.abs(a[1] - b[1]) < 1e-4 && math.abs(a[2] - b[2]) < 1e-4,
			"row %d: same-level shared vertex %v != %v", row, a, b,
		)
	}
}

// A fine chunk welded to a coarser (+X) neighbour: every +X boundary vertex lands
// on the coarse neighbour's *rendered* (morphed) edge, so the shared edge is
// watertight at any camera distance. The vertex snaps tangentially onto the coarse
// lattice (X stays on the chunk edge). The camera is placed so the coarse chunk's
// morph is active (intermediate k), exercising the morph-aware weld rather than
// only its k=0 reduction.
@(test)
terrain_cross_level_seam_welded :: proc(t: ^testing.T) {
	width := 17
	h := make([]f32, width * width)
	defer delete(h)
	for z in 0 ..< width {
		for x in 0 ..< width do h[z * width + x] = f32(x * 5 + z * z)
	}
	// Coarse block: 9 samples at world stride 2.
	cw := 9
	hc := make([]f32, cw * cw)
	defer delete(hc)
	for z in 0 ..< cw {
		for x in 0 ..< cw do hc[z * cw + x] = h[(2 * z) * width + 2 * x]
	}
	origin := [2]f32{0, 0}
	cell := f32(1)
	eye := [2]f32{16, -15}
	subdivide := f32(0.35)
	fine := Terrain_Node {
		gp    = {0, 0, 16, 16},
		grid  = {1, 17, 17, 0},
		page  = {0, 0, 0, 17},
		morph = {0, 2, 0, 0}, // +X neighbour is level 1 (step 2)
	}
	// A level-1 chunk spanning 32 cells (q*step with the same q as the fine chunk),
	// matching the shader's coarse_extent = coarse step * quads.
	coarse := Terrain_Node {
		gp    = {16, 0, 32, 32},
		grid  = {2, 9, 9, 0},
		page  = {0, 0, 0, 9},
		morph = {0, 0, 0, 0},
	}
	for row in 0 ..< 17 {
		fine_p := testterrain_vertex(fine, h, width, cell, origin, eye, subdivide, u32(row * 17 + 16))
			snap_z := math.floor(f32(row) / 2 + 0.5) * 2
		// X stays on the chunk edge; Z snaps onto the coarse lattice.
		testing.expectf(
			t,
			math.abs(fine_p[0] - (origin[0] + 16 * cell)) < 1e-4 &&
			math.abs(fine_p[2] - (origin[1] + snap_z * cell)) < 1e-4,
			"row %d: fine XZ %v off snapped lattice", row, fine_p,
		)
		// Coarse edge at column 16 interpolates its rendered step-2 vertices.
		e0 := snap_z
		e1 := min(e0 + 2, 16)
		c0 := testterrain_vertex(coarse, hc, cw, cell, origin, eye, subdivide, testterrain_vid_at(coarse, 16, e0))
		c1 := testterrain_vertex(coarse, hc, cw, cell, origin, eye, subdivide, testterrain_vid_at(coarse, 16, e1))
		tp := e1 > e0 ? (snap_z - e0) / (e1 - e0) : f32(0)
		cy := c0[1] * (1 - tp) + c1[1] * tp
		testing.expectf(
			t, math.abs(fine_p[1] - cy) < 1e-4,
			"row %d: fine welded Y %v != coarse rendered edge Y %v", row, fine_p[1], cy,
		)
	}
}

// The height-only morph is 0 within the subdivision distance (the vertex keeps its
// own sample) and 1 at twice that distance (it sits exactly on the parent lattice),
// so the LOD switch it precedes is height-continuous - no discrete pop.
@(test)
terrain_vertex_morph_completes_at_parent :: proc(t: ^testing.T) {
	width := 17
	h := make([]f32, width * width)
	defer delete(h)
	for z in 0 ..< width {
		for x in 0 ..< width do h[z * width + x] = f32(x * x + z * z)
	}
	origin := [2]f32{0, 0}
	cell := f32(1)
	subdivide := f32(0.35)
	node := Terrain_Node {
		gp    = {0, 0, 16, 16},
		grid  = {1, 17, 17, 0},
		page  = {0, 0, 0, 17},
		morph = {0, 0, 0, 0},
	}
	// (9,9) is off the parent lattice (spacing 2), so the bilinear target differs
	// from its own sample.
	vid := u32(9 * 17 + 9)
	near := testterrain_vertex(node, h, width, cell, origin, {9, 9}, subdivide, vid)
	testing.expectf(t, math.abs(near[1] - h[9 * 17 + 9]) < 1e-4, "near vertex morphed early: %v", near[1])

	subdist := subdivide * f32(TERRAIN_CHUNK_QUADS)
	eye := [2]f32{9, 9 - 2 * subdist}
	far := testterrain_vertex(node, h, width, cell, origin, eye, subdivide, vid)
	parent := testterrain_lattice_bilinear(h, 0, width, 0, 0, 1, 9, 9, 2)
	testing.expectf(t, math.abs(far[1] - parent) < 1e-4, "far vertex Y %v != parent bilinear %v", far[1], parent)
}

// Multi-level corner chain: the packed corner metadata carries the perpendicular
// weld band level (low nibble) and the terminal corner chain level (high nibble).
// At the corner the target is the terminal leaf's own morphed lattice vertex, not
// the first perpendicular neighbour's welded edge (which may itself weld on).
@(test)
terrain_weld_corner_terminal_level_target :: proc(t: ^testing.T) {
	width := 257
	h := make([]f32, width * width)
	defer delete(h)
	for z in 0 ..< width {
		for x in 0 ..< width do h[z * width + x] = f32(x*x + z*z)
	}
	eye := [2]f32{1000, 1000}
	subdivide := f32(0.01)
	// Coarse neighbour step 4 (chunk side 128, corner at 128). The perpendicular
	// weld band level is 3 (step 8), while the corner chain terminal is level 7
	// (step 128, parent spacing 256) so the corner morph differs from the raw/one-
	// level target: meta byte 0x73 at the -X edge's negative endpoint.
	y := testterrain_coarse_rendered_edge(
		h, 0, width, 0, 0, 1,
		128, 128, 128, 4, 0x73, true, eye, subdivide,
	)
	want := testterrain_coarse_vertex_y(
		h, 0, width, 0, 0, 1,
		128, 128, 128, 128 * f32(TERRAIN_CHUNK_QUADS), eye, subdivide,
	)
	one_level := testterrain_coarse_vertex_y(
		h, 0, width, 0, 0, 1,
		128, 128, 8, 8 * f32(TERRAIN_CHUNK_QUADS), eye, subdivide,
	)
	testing.expectf(t, math.abs(y - want) < 1e-4, "terminal target %v != %v", y, want)
	testing.expectf(t, math.abs(one_level - want) > 1e-2, "test does not distinguish chain terminal (%v vs %v)", one_level, want)
}
