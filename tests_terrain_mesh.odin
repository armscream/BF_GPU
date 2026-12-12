// Pins the Stage 2 GPU terrain surface math: the per-node grid-coordinate
// derivation and the CDLOD morph. These mirror Terrain.vert exactly, so the
// shader's inputs (node constants, height field, morph band) are validated
// without a running device. The cross-LOD case asserts the seam closes when the
// finer node is fully morphed and the coarser node is not.

package BF_GPU

import "core:math"
import "core:testing"

@(private)
testterrain_height :: proc(h: []f32, base, width, lx, lz: int) -> f32 {
	x := clamp(lx, 0, width - 1)
	z := clamp(lz, 0, width - 1)
	return h[base + z * width + x]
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
	eye: [3]f32,
	vid: u32,
) -> [3]f32 {
	cols := max(int(node.grid[1]), 1)
	rows := max(int(node.grid[2]), 1)
	i := int(vid) % cols
	j := min(int(vid) / cols, rows - 1)
	step := max(node.grid[0], 1)

	gx := node.gp[0] + min(f32(i) * step, node.gp[2])
	gz := node.gp[1] + min(f32(j) * step, node.gp[3])
	// page[0] is now the absolute pool base; morph[2] the sample stride in cells.
	base := int(node.page[0])
	bx := int(node.page[1])
	bz := int(node.page[2])
	hstep := max(int(node.morph[2]), 1)
	hcell := cell * f32(hstep)

	lx := (int(gx) - bx) / hstep
	lz := (int(gz) - bz) / hstep
	p_fine := [3]f32{
		origin[0] + gx * cell,
		testterrain_height(h, base, width, lx, lz),
		origin[1] + gz * cell,
	}

	dx := p_fine[0] - eye[0]
	dy := p_fine[1] - eye[1]
	dz := p_fine[2] - eye[2]
	dist := math.sqrt(dx * dx + dy * dy + dz * dz)
	span := max(node.morph[1] - node.morph[0], 1e-3)
	k := clamp((dist - node.morph[0]) / span, 0, 1)

	coarse := step * 2
	gxc := f32(math.floor(gx / coarse)) * coarse
	gzc := f32(math.floor(gz / coarse)) * coarse
	lxc := (int(gxc) - bx) / hstep
	lzc := (int(gzc) - bz) / hstep
	p_coarse := [3]f32{
		origin[0] + gxc * cell,
		testterrain_height(h, base, width, lxc, lzc),
		origin[1] + gzc * cell,
	}

	return p_fine * (1 - k) + p_coarse * k
}

@(private)
testterrain_normal :: proc(h: []f32, base, width: int, cell: f32, lx, lz: int) -> [3]f32 {
	hl := testterrain_height(h, base, width, lx - 1, lz)
	hr := testterrain_height(h, base, width, lx + 1, lz)
	hd := testterrain_height(h, base, width, lx, lz - 1)
	hu := testterrain_height(h, base, width, lx, lz + 1)
	inv := 1.0 / max(2.0 * cell, 1e-6)
	n := [3]f32{(hl - hr) * inv, 1.0, (hd - hu) * inv}
	l := math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
	if l > 1e-8 do n = {n[0] / l, n[1] / l, n[2] / l}
	return n
}

// testterrain_morph_normal mirrors the shader's normal morph: fine/coarse normals
// blended by the same distance factor as the position.
@(private)
testterrain_morph_normal :: proc(
	node: Terrain_Node,
	h: []f32,
	width: int,
	cell: f32,
	origin: [2]f32,
	eye: [3]f32,
	vid: u32,
) -> [3]f32 {
	cols := max(int(node.grid[1]), 1)
	rows := max(int(node.grid[2]), 1)
	i := int(vid) % cols
	j := min(int(vid) / cols, rows - 1)
	step := max(node.grid[0], 1)
	gx := node.gp[0] + min(f32(i) * step, node.gp[2])
	gz := node.gp[1] + min(f32(j) * step, node.gp[3])
	base := int(node.page[0])
	bx := int(node.page[1])
	bz := int(node.page[2])
	hstep := max(int(node.morph[2]), 1)
	hcell := cell * f32(hstep)

	px := origin[0] + gx * cell
	py := testterrain_height(h, base, width, (int(gx) - bx) / hstep, (int(gz) - bz) / hstep)
	pz := origin[1] + gz * cell
	dx := px - eye[0]
	dy := py - eye[1]
	dz := pz - eye[2]
	dist := math.sqrt(dx * dx + dy * dy + dz * dz)
	span := max(node.morph[1] - node.morph[0], 1e-3)
	k := clamp((dist - node.morph[0]) / span, 0, 1)

	coarse := step * 2
	gxc := f32(math.floor(gx / coarse)) * coarse
	gzc := f32(math.floor(gz / coarse)) * coarse
	nf := testterrain_normal(h, base, width, hcell, (int(gx) - bx) / hstep, (int(gz) - bz) / hstep)
	nc := testterrain_normal(h, base, width, hcell, (int(gxc) - bx) / hstep, (int(gzc) - bz) / hstep)
	n := nf * (1 - k) + nc * k
	l := math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
	if l > 1e-8 do n = {n[0] / l, n[1] / l, n[2] / l}
	return n
}

// The morphed normal matches the coarse neighbour across a LOD seam: both sample
// the same height neighbourhood once the fine node is fully morphed.
@(test)
terrain_cross_lod_normals_match_after_morph :: proc(t: ^testing.T) {
	width := 17
	h := make([]f32, width * width)
	defer delete(h)
	for z in 0 ..< width {
		for x in 0 ..< width do h[z * width + x] = f32(x * x + z * 3)
	}
	origin := [2]f32{0, 0}
	cell := f32(1)
	eye := [3]f32{0, 1e6, 0}

	fine := Terrain_Node {gp = {0, 0, 16, 16}, grid = {1, 17, 17, 0}, morph = {0, 1e-3, 0, 0}}
	coarse := Terrain_Node {gp = {16, 0, 16, 16}, grid = {2, 9, 9, 1}, morph = {1e9, 2e9, 0, 0}}

	for row in 1 ..< 16 {
		if row % 2 == 0 do continue
		fn := testterrain_morph_normal(fine, h, width, cell, origin, eye, u32(row * 17 + 16))
		cn := testterrain_morph_normal(coarse, h, width, cell, origin, eye, u32(((row - 1) / 2) * 9))
		testing.expectf(
			t,
			math.abs(fn[0] - cn[0]) < 1e-4 &&
			math.abs(fn[1] - cn[1]) < 1e-4 &&
			math.abs(fn[2] - cn[2]) < 1e-4,
			"row %d: normal %v != %v", row, fn, cn,
		)
	}
}

@(test)
terrain_node_grid_coordinate_decodes_index :: proc(t: ^testing.T) {
	node := Terrain_Node {
		gp    = {0, 0, 16, 16},
		grid  = {1, 17, 17, 0},
		morph = {1e9, 2e9, 0, 0},
	}
	h := make([]f32, 17 * 17)
	defer delete(h)
	eye := [3]f32{0, 100, 0}
	origin := [2]f32{10, 20}

	// (i=0,j=0) is the tile corner; (i=16,j=0) is its +X edge; (i=0,j=16) +Z.
	p00 := testterrain_vertex(node, h, 17, 1.0, origin, eye, 0)
	p10 := testterrain_vertex(node, h, 17, 1.0, origin, eye, 16)
	p01 := testterrain_vertex(node, h, 17, 1.0, origin, eye, u32(16 * 17))
	testing.expect_value(t, p00, ([3]f32{10, 0, 20}))
	testing.expect_value(t, p10, ([3]f32{26, 0, 20}))
	testing.expect_value(t, p01, ([3]f32{10, 0, 36}))
}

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
	eye := [3]f32{0, 1e6, 0}

	// k = 0: the fine vertex is unchanged.
	node_fine := Terrain_Node {gp = {0, 0, 16, 16}, grid = {1, 17, 17, 0}, morph = {1e9, 2e9, 0, 0}}
	// k = 1: fully morphed toward the next coarser grid.
	node_coarse := Terrain_Node {gp = {0, 0, 16, 16}, grid = {1, 17, 17, 0}, morph = {0, 1e-3, 0, 0}}

	odd := testterrain_vertex(node_fine, h, width, 1.0, origin, eye, 1 * 17 + 1)
	// Odd (i=1,j=1) samples the true height, not a snapped one.
	testing.expect_value(t, odd, ([3]f32{1, 5, 1}))

	morphed := testterrain_vertex(node_coarse, h, width, 1.0, origin, eye, 1 * 17 + 1)
	// floor(1/2)*2 = 0 on both axes, so it lands on the (0,0) coarse vertex.
	testing.expect_value(t, morphed, ([3]f32{0, 0, 0}))

	// An even vertex is already on the coarse grid and does not move.
	even := testterrain_vertex(node_coarse, h, width, 1.0, origin, eye, 2 * 17 + 2)
	testing.expect_value(t, even, ([3]f32{2, 10, 2}))
}

// A finer node fully morphed (k = 1) and a neighbouring coarser node at its own
// LOD (k = 0) agree on the shared edge: every odd fine edge vertex collapses onto
// the coarse vertex below it, so no crack remains.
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
	origin := [2]f32{0, 0}
	cell := f32(1)
	eye := [3]f32{0, 1e6, 0}

	// Fine tile (0..16) at step 1, fully morphed to the next coarser grid.
	fine := Terrain_Node {
		gp    = {0, 0, 16, 16},
		grid  = {1, 17, 17, 0},
		morph = {0, 1e-3, 0, 0},
	}
	// Coarse tile (16..32) at step 2, at its own LOD (no morph). The shared edge
	// is gx = 16, which is the fine tile's right column and the coarse tile's
	// left column.
	coarse := Terrain_Node {
		gp    = {16, 0, 16, 16},
		grid  = {2, 9, 9, 1},
		morph = {1e9, 2e9, 0, 0},
	}

	// For every odd row on gx = 16, the fine vertex collapses to the even coarse
	// vertex below it, and that coarse vertex is present on the coarse tile's
	// left column.
	for row in 1 ..< 16 {
		// Fine tile: i = 16, j = row.
		fine_p := testterrain_vertex(fine, h, width, cell, origin, eye, u32(row * 17 + 16))
		if row % 2 == 1 {
			// The odd fine vertex maps to the coarse vertex at row-1 (coarse tile
			// i = 0, j = (row-1)/2 on its step-2 grid).
			below := testterrain_vertex(coarse, h, width, cell, origin, eye, u32(((row - 1) / 2) * 9))
			testing.expectf(
				t,
				math.abs(fine_p[0] - below[0]) < 1e-4 &&
				math.abs(fine_p[1] - below[1]) < 1e-4 &&
				math.abs(fine_p[2] - below[2]) < 1e-4,
				"row %d: fine edge %v != coarse edge %v", row, fine_p, below,
			)
		}
	}
}
