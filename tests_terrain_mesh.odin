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
	gx, gz := testterrain_grid(node, vid)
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

	lx := (int(gx) - bx) / hstep
	lz := (int(gz) - bz) / hstep
	y_fine := testterrain_height(h, base, width, lx, lz, rx, rz)

	// Height-only geomorph: ease toward the parent lattice by the per-vertex weight.
	y := y_fine
	k_own := testterrain_morph_weight(testterrain_vertex_dist(eye_cell, gx, gz), node.gp[2], lod_subdivide)
	if k_own > 0 {
		y_parent := testterrain_lattice_bilinear(h, base, width, bx, bz, hstep, gx, gz, 2 * step, rx, rz)
		y = y_fine + (y_parent - y_fine) * k_own
	}

	// Morph-aware seam weld. node.morph holds the coarser-neighbour step (world
	// cells) per edge: -X, +X, -Z, +Z; 0 = none. The target is the coarse neighbour's
	// rendered edge, which includes that chunk's own morph. At a corner the on-edge
	// (primary) neighbour may itself weld toward a coarser perpendicular one, so the
	// primary target is blended toward that coarser edge by its weight (mirrors
	// Terrain.vert).
	wnx, wpx, wnz, wpz := node.morph[0], node.morph[1], node.morph[2], node.morph[3]
	if wnx > 0 || wpx > 0 || wnz > 0 || wpz > 0 {
		q := max(node.grid[1] - 1, 1)
		dnx := gx - node.gp[0]
		dpx := (node.gp[0] + node.gp[2]) - gx
		dnz := gz - node.gp[1]
		dpz := (node.gp[1] + node.gp[3]) - gz

		cw: [4]f32
		ccs: [4]f32
		chh: [4]f32
		nc := 0
		if wnx > 0 {
			w := clamp(1 - dnx / wnx, 0, 1)
			if w > 0 { cw[nc] = w; ccs[nc] = wnx; chh[nc] = testterrain_weld_x(h, base, width, bx, bz, hstep, node.gp[0], gz, wnx, wnx * q, eye_cell, lod_subdivide, rx, rz); nc += 1 }
		}
		if wpx > 0 {
			w := clamp(1 - dpx / wpx, 0, 1)
			if w > 0 { cw[nc] = w; ccs[nc] = wpx; chh[nc] = testterrain_weld_x(h, base, width, bx, bz, hstep, node.gp[0] + node.gp[2], gz, wpx, wpx * q, eye_cell, lod_subdivide, rx, rz); nc += 1 }
		}
		if wnz > 0 {
			w := clamp(1 - dnz / wnz, 0, 1)
			if w > 0 { cw[nc] = w; ccs[nc] = wnz; chh[nc] = testterrain_weld_z(h, base, width, bx, bz, hstep, gx, node.gp[1], wnz, wnz * q, eye_cell, lod_subdivide, rx, rz); nc += 1 }
		}
		if wpz > 0 {
			w := clamp(1 - dpz / wpz, 0, 1)
			if w > 0 { cw[nc] = w; ccs[nc] = wpz; chh[nc] = testterrain_weld_z(h, base, width, bx, bz, hstep, gx, node.gp[1] + node.gp[3], wpz, wpz * q, eye_cell, lod_subdivide, rx, rz); nc += 1 }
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
			pw := cw[pi]
			target := chh[pi]
			if si >= 0 { target = chh[pi] + (chh[si] - chh[pi]) * cw[si] }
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
// lattice: an odd boundary vertex takes the coarse edge's linear-interpolated
// height while its XZ stays fixed. Interior and even-lattice vertices are
// unaffected. Nothing here depends on the camera.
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

	// +X edge, odd z = 15: welded to the coarse lattice (z0=14, z1=16).
	// h(16,14)=276, h(16,16)=336 -> interp at t=0.5 = 306 (fine height would be 305).
	odd := testterrain_vertex(node, h, width, 1.0, origin, {0, 0}, TESTTERRAIN_NO_MORPH, u32(15 * 17 + 16))
	testing.expect_value(t, odd, ([3]f32{16, 306, 15}))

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
// watertight at any camera distance. The fine XZ never moves. The camera is placed
// so the coarse chunk's morph is active (intermediate k), exercising the
// morph-aware weld rather than only its k=0 reduction.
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
		// XZ must be fixed at the fine lattice.
		testing.expectf(
			t,
			math.abs(fine_p[0] - (origin[0] + 16 * cell)) < 1e-4 &&
			math.abs(fine_p[2] - (origin[1] + f32(row) * cell)) < 1e-4,
			"row %d: fine XZ moved: %v", row, fine_p,
		)
		// Coarse edge at column 16 interpolates its rendered step-2 vertices.
		e0 := f32((row / 2) * 2)
		e1 := min(e0 + 2, 16)
		c0 := testterrain_vertex(coarse, hc, cw, cell, origin, eye, subdivide, testterrain_vid_at(coarse, 16, e0))
		c1 := testterrain_vertex(coarse, hc, cw, cell, origin, eye, subdivide, testterrain_vid_at(coarse, 16, e1))
		tp := e1 > e0 ? (f32(row) - e0) / (e1 - e0) : f32(0)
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

	subdist := subdivide * 16
	eye := [2]f32{9, 9 - 2 * subdist}
	far := testterrain_vertex(node, h, width, cell, origin, eye, subdivide, vid)
	parent := testterrain_lattice_bilinear(h, 0, width, 0, 0, 1, 9, 9, 2)
	testing.expectf(t, math.abs(far[1] - parent) < 1e-4, "far vertex Y %v != parent bilinear %v", far[1], parent)
}
