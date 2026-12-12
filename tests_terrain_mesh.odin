// Pins the GPU terrain surface math: the per-chunk grid-coordinate derivation and
// the world-anchored per-edge CDLOD geomorph. These mirror Terrain.vert exactly,
// so the shader's inputs (node constants, height field, per-edge morph targets)
// are validated without a running device. The cross-LOD cases assert the seam
// closes when the finer chunk is fully morphed onto the coarser neighbour's grid
// and the coarser chunk does not morph.

package BF_GPU

import "core:math"
import "core:testing"

@(private)
testterrain_height :: proc(h: []f32, base, width, lx, lz: int) -> f32 {
	x := clamp(lx, 0, width - 1)
	z := clamp(lz, 0, width - 1)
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

// testterrain_morph_k mirrors the shader's per-edge geomorph factor and target.
@(private)
testterrain_morph_k :: proc(node: Terrain_Node, gx, gz: f32) -> (k, target: f32) {
	step := max(node.grid[0], 1)
	band := max(node.morph[0], 1)
	ex_min := (gx - node.gp[0]) / step
	ex_max := ((node.gp[0] + node.gp[2]) - gx) / step
	ez_min := (gz - node.gp[1]) / step
	ez_max := ((node.gp[1] + node.gp[3]) - gz) / step
	target = step
	kk := clamp(1.0 - ex_min / band, 0, 1)
	if node.hole[0] > 0.5 && kk > k { k = kk; target = node.hole[0] }
	kk = clamp(1.0 - ez_min / band, 0, 1)
	if node.hole[1] > 0.5 && kk > k { k = kk; target = node.hole[1] }
	kk = clamp(1.0 - ex_max / band, 0, 1)
	if node.hole[2] > 0.5 && kk > k { k = kk; target = node.hole[2] }
	kk = clamp(1.0 - ez_max / band, 0, 1)
	if node.hole[3] > 0.5 && kk > k { k = kk; target = node.hole[3] }
	return clamp(k, 0, 1), target
}

// testterrain_vertex mirrors Terrain.vert's grid decode + morph for one
// index-buffer entry.
@(private)
testterrain_vertex :: proc(
	node: Terrain_Node,
	h: []f32,
	width: int,
	cell: f32,
	origin: [2]f32,
	vid: u32,
) -> [3]f32 {
	gx, gz := testterrain_grid(node, vid)
	base := int(node.page[0])
	bx := int(node.page[1])
	bz := int(node.page[2])
	hstep := max(int(node.morph[2]), 1)

	p_fine := [3]f32 {
		origin[0] + gx * cell,
		testterrain_height(h, base, width, (int(gx) - bx) / hstep, (int(gz) - bz) / hstep),
		origin[1] + gz * cell,
	}

	k, target := testterrain_morph_k(node, gx, gz)
	if k <= 0 do return p_fine

	step := max(node.grid[0], 1)
	tstep := max(target, step * 2)
	gxc := f32(math.floor(gx / tstep + 0.5)) * tstep
	gzc := f32(math.floor(gz / tstep + 0.5)) * tstep
	p_coarse := [3]f32 {
		origin[0] + gxc * cell,
		testterrain_height(h, base, width, (int(gxc) - bx) / hstep, (int(gzc) - bz) / hstep),
		origin[1] + gzc * cell,
	}
	return p_fine * (1 - k) + p_coarse * k
}

@(private)
testterrain_normal :: proc(h: []f32, base, width: int, cell: f32, lx, lz, stride: int) -> [3]f32 {
	s := max(stride, 1)
	hl := testterrain_height(h, base, width, lx - s, lz)
	hr := testterrain_height(h, base, width, lx + s, lz)
	hd := testterrain_height(h, base, width, lx, lz - s)
	hu := testterrain_height(h, base, width, lx, lz + s)
	inv := 1.0 / max(2.0 * cell * f32(s), 1e-6)
	n := [3]f32{(hl - hr) * inv, 1.0, (hd - hu) * inv}
	l := math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
	if l > 1e-8 do n = {n[0] / l, n[1] / l, n[2] / l}
	return n
}

// testterrain_morph_normal mirrors the shader's normal morph: fine/coarse normals
// blended by the same edge factor as the position.
@(private)
testterrain_morph_normal :: proc(
	node: Terrain_Node,
	h: []f32,
	width: int,
	cell: f32,
	vid: u32,
) -> [3]f32 {
	gx, gz := testterrain_grid(node, vid)
	base := int(node.page[0])
	bx := int(node.page[1])
	bz := int(node.page[2])
	hstep := max(int(node.morph[2]), 1)
	hcell := cell * f32(hstep)

	n_fine := testterrain_normal(h, base, width, hcell, (int(gx) - bx) / hstep, (int(gz) - bz) / hstep, 1)
	k, target := testterrain_morph_k(node, gx, gz)
	if k <= 0 do return n_fine

	step := max(node.grid[0], 1)
	tstep := max(target, step * 2)
	gxc := f32(math.floor(gx / tstep + 0.5)) * tstep
	gzc := f32(math.floor(gz / tstep + 0.5)) * tstep
	n_coarse := testterrain_normal(h, base, width, hcell, (int(gxc) - bx) / hstep, (int(gzc) - bz) / hstep, 2)
	n := n_fine * (1 - k) + n_coarse * k
	l := math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
	if l > 1e-8 do n = {n[0] / l, n[1] / l, n[2] / l}
	return n
}

@(test)
terrain_node_grid_coordinate_decodes_index :: proc(t: ^testing.T) {
	node := Terrain_Node {
		gp    = {0, 0, 16, 16},
		grid  = {1, 17, 17, 0},
		morph = {1e9, 0, 1, 0},
	}
	h := make([]f32, 17 * 17)
	defer delete(h)
	origin := [2]f32{10, 20}

	// (i=0,j=0) is the chunk corner; (i=16,j=0) its +X edge; (i=0,j=16) +Z.
	p00 := testterrain_vertex(node, h, 17, 1.0, origin, 0)
	p10 := testterrain_vertex(node, h, 17, 1.0, origin, 16)
	p01 := testterrain_vertex(node, h, 17, 1.0, origin, u32(16 * 17))
	testing.expect_value(t, p00, ([3]f32{10, 0, 20}))
	testing.expect_value(t, p10, ([3]f32{26, 0, 20}))
	testing.expect_value(t, p01, ([3]f32{10, 0, 36}))
}

// The interior of a chunk is untouched (no morph targets); an edge that faces a
// coarser neighbour snaps its boundary vertices onto the coarser lattice.
@(test)
terrain_morph_identity_and_full_coarse :: proc(t: ^testing.T) {
	width := 17
	h := make([]f32, width * width)
	defer delete(h)
	// A ramp so positions vary, exposing a wrong height sample.
	for z in 0 ..< width {
		for x in 0 ..< width do h[z * width + x] = f32(x * 2 + z * 3)
	}
	origin := [2]f32{0, 0}

	// All four edges morph onto a step-2 neighbour; band = 1 segment so only the
	// exact boundary row snaps.
	node := Terrain_Node {
		gp    = {0, 0, 16, 16},
		grid  = {1, 17, 17, 0},
		morph = {1.0, 0, 1, 0},
		hole  = {2, 2, 2, 2},
	}

	// Interior (i=8,j=8) has k = 0 and samples the true height: h = 2*8 + 3*8 = 40.
	interior := testterrain_vertex(node, h, width, 1.0, origin, 8 * 17 + 8)
	testing.expect_value(t, interior, ([3]f32{8, 40, 8}))

	// Boundary vertex (i=1,j=0) snaps onto the step-2 lattice: (2,0), h = 4.
	edge := testterrain_vertex(node, h, width, 1.0, origin, 1)
	testing.expect_value(t, edge, ([3]f32{2, 4, 0}))

	// The (0,0) corner is already on the coarse lattice and does not move.
	corner := testterrain_vertex(node, h, width, 1.0, origin, 0)
	testing.expect_value(t, corner, ([3]f32{0, 0, 0}))
}

// A finer chunk fully morphed on its +X edge and a neighbouring coarser chunk at
// its own LOD agree on the shared edge: every fine edge vertex lands on a coarse
// vertex of the adjacent column, so no crack remains.
@(test)
terrain_cross_lod_edge_closes_after_morph :: proc(t: ^testing.T) {
	width := 17
	h := make([]f32, width * width)
	defer delete(h)
	for z in 0 ..< width {
		for x in 0 ..< width {
			h[z * width + x] = f32(x * 5 + z * 7)
		}
	}
	// The coarse chunk's height block is sampled at stride 2 (its own step).
	cw := (width - 1) / 2 + 1
	hc := make([]f32, cw * cw)
	defer delete(hc)
	for z in 0 ..< cw {
		for x in 0 ..< cw do hc[z * cw + x] = h[(2 * z) * width + 2 * x]
	}
	origin := [2]f32{0, 0}
	cell := f32(1)

	// Fine chunk (0..16) at step 1; only its +X edge morphs (toward step 2). A
	// wide band makes the whole edge column snap.
	fine := Terrain_Node {
		gp    = {0, 0, 16, 16},
		grid  = {1, 17, 17, 0},
		morph = {1e6, 0, 1, 0},
		hole  = {0, 0, 2, 0},
	}
	// Coarse chunk (16..32) at step 2; its +X edge faces nothing coarser, so it
	// draws at its own LOD. The shared edge is gx = 16.
	coarse := Terrain_Node {
		gp    = {16, 0, 16, 16},
		grid  = {2, 9, 9, 0},
		morph = {1e6, 0, 2, 0},
		hole  = {0, 0, 0, 0},
	}

	for row in 0 ..< 17 {
		fine_p := testterrain_vertex(fine, h, width, cell, origin, u32(row * 17 + 16))
		// The shader snaps gz to the nearest step-2 lattice row.
		j := int(math.floor(f32(row) / 2.0 + 0.5))
		coarse_p := testterrain_vertex(coarse, hc, cw, cell, origin, u32(j * 9 + 0))
		testing.expectf(
			t,
			math.abs(fine_p[0] - coarse_p[0]) < 1e-4 &&
			math.abs(fine_p[1] - coarse_p[1]) < 1e-4 &&
			math.abs(fine_p[2] - coarse_p[2]) < 1e-4,
			"row %d: fine edge %v != coarse edge %v", row, fine_p, coarse_p,
		)
	}
}

// The morphed normal matches the coarse neighbour across a LOD seam: both sample
// the same height neighbourhood once the fine chunk is fully morphed.
@(test)
terrain_cross_lod_normals_match_after_morph :: proc(t: ^testing.T) {
	width := 17
	h := make([]f32, width * width)
	defer delete(h)
	for z in 0 ..< width {
		for x in 0 ..< width do h[z * width + x] = f32(x * x + z * 3)
	}
	cw := (width - 1) / 2 + 1
	hc := make([]f32, cw * cw)
	defer delete(hc)
	for z in 0 ..< cw {
		for x in 0 ..< cw do hc[z * cw + x] = h[(2 * z) * width + 2 * x]
	}
	cell := f32(1)

	fine := Terrain_Node {
		gp    = {0, 0, 16, 16},
		grid  = {1, 17, 17, 0},
		morph = {1e6, 0, 1, 0},
		hole  = {0, 0, 2, 0},
	}
	coarse := Terrain_Node {
		gp    = {16, 0, 16, 16},
		grid  = {2, 9, 9, 0},
		morph = {1e6, 0, 2, 0},
		hole  = {0, 0, 0, 0},
	}

	for row in 0 ..< 17 {
		fn := testterrain_morph_normal(fine, h, width, cell, u32(row * 17 + 16))
		j := int(math.floor(f32(row) / 2.0 + 0.5))
		cn := testterrain_morph_normal(coarse, hc, cw, cell, u32(j * 9 + 0))
		testing.expectf(
			t,
			math.abs(fn[0] - cn[0]) < 1e-4 &&
			math.abs(fn[1] - cn[1]) < 1e-4 &&
			math.abs(fn[2] - cn[2]) < 1e-4,
			"row %d: normal %v != %v", row, fn, cn,
		)
	}
}
