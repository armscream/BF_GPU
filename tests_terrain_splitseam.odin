package BF_GPU

import "core:math"
import "core:sync"
import "core:testing"

@(private)
Splitseam_Chunk :: struct {
	coord:    [2]int,
	size:     int,
	step:     int,
	segments: int,
	edges_x:  u32,
	edges_z:  u32,
	meta_x:   u32,
	meta_z:   u32,
	page:     [4]i32,
	level:    int,
}

@(private)
splitseam_node :: proc(c: Splitseam_Chunk) -> Terrain_Node {
	q := f32(c.segments + 1)
	edge_step :: proc(packed: u32, shift: u32) -> f32 {
		lvl := (packed >> shift) & 0xFF
		return lvl > 0 ? f32(u32(1) << lvl) : 0
	}
	return Terrain_Node {
		gp    = {f32(c.coord[0]), f32(c.coord[1]), f32(c.size), f32(c.size)},
		grid  = {f32(c.step), q, q, 0},
		morph = {
			edge_step(c.edges_x, 0),
			edge_step(c.edges_x, 8),
			edge_step(c.edges_z, 0),
			edge_step(c.edges_z, 8),
		},
		page  = {f32(c.page[0]), f32(c.page[1]), f32(c.page[2]), f32(c.page[3])},
		weld  = {
			f32(c.meta_x & 0xFFFF),
			f32((c.meta_x >> 16) & 0xFFFF),
			f32(c.meta_z & 0xFFFF),
			f32((c.meta_z >> 16) & 0xFFFF),
		},
	}
}

@(private)
splitseam_corner_terminal_level :: proc(
	cells, max_level: int, subdivide: f32, base_level: int, eye_x, eye_z: f32,
	px, pz, bx, bz, coarse_level: int,
) -> int {
	q := 0
	if bx >= px do q |= 1
	if bz >= pz do q |= 2
	lv: [4]int
	lv[0] = terrain_gpu_leaf_level_at_cell(cells, max_level, subdivide, base_level, eye_x, eye_z, px - 1, pz - 1)
	lv[1] = terrain_gpu_leaf_level_at_cell(cells, max_level, subdivide, base_level, eye_x, eye_z, px, pz - 1)
	lv[2] = terrain_gpu_leaf_level_at_cell(cells, max_level, subdivide, base_level, eye_x, eye_z, px - 1, pz)
	lv[3] = terrain_gpu_leaf_level_at_cell(cells, max_level, subdivide, base_level, eye_x, eye_z, px, pz)
	cur := lv[q]
	if cur < 0 do cur = coarse_level
	for _ in 0 ..< 4 {
		qx := q ~ 1
		qz := q ~ 2
		lx, lz := lv[qx], lv[qz]
		cx := lx > cur
		cz := lz > cur
		if !cx && !cz do break
		if cx && (!cz || lx <= lz) {
			q, cur = qx, lx
		} else {
			q, cur = qz, lz
		}
	}
	return cur
}

@(private)
splitseam_gpu_perp_context :: proc(
	cells, max_level: int, subdivide: f32, base_level: int, eye_x, eye_z: f32,
	edge_id, ox, oz, side, coarse_level, cap_level: int,
) -> (neg_lvl, pos_lvl, neg_term, pos_term, c_along0, c_side, c_sub_side: int) {
	side_c := int(TERRAIN_CHUNK_QUADS) << uint(coarse_level)
	c_side = side_c
	split_log_c := coarse_level > cap_level ? min(coarse_level - cap_level, 5) : 0
	segments_c := int(TERRAIN_CHUNK_QUADS) >> uint(split_log_c)
	c_sub_side = segments_c << uint(coarse_level)
	switch edge_id {
	case 0, 1:
		mid_z := oz + side / 2
		cz_c := terrain_floor_div(mid_z, side_c) * side_c
		cx_c := edge_id == 0 ? ox - side_c : ox + side
		edge_x := edge_id == 0 ? ox : ox + side
		c_along0 = cz_c
		neg_lvl = terrain_gpu_edge_neighbour_level(cells, max_level, subdivide, base_level, eye_x, eye_z, cx_c, cz_c - 1, cx_c + side_c, cz_c - 1, coarse_level)
		pos_lvl = terrain_gpu_edge_neighbour_level(cells, max_level, subdivide, base_level, eye_x, eye_z, cx_c, cz_c + side_c, cx_c + side_c, cz_c + side_c, coarse_level)
		bx := edge_id == 0 ? edge_x - 1 : edge_x
		if neg_lvl > 0 do neg_term = splitseam_corner_terminal_level(cells, max_level, subdivide, base_level, eye_x, eye_z, edge_x, cz_c, bx, cz_c, coarse_level)
		if pos_lvl > 0 do pos_term = splitseam_corner_terminal_level(cells, max_level, subdivide, base_level, eye_x, eye_z, edge_x, cz_c + side_c, bx, cz_c + side_c - 1, coarse_level)
	case 2, 3:
		mid_x := ox + side / 2
		cx_c := terrain_floor_div(mid_x, side_c) * side_c
		cz_c := edge_id == 2 ? oz - side_c : oz + side
		edge_z := edge_id == 2 ? oz : oz + side
		c_along0 = cx_c
		neg_lvl = terrain_gpu_edge_neighbour_level(cells, max_level, subdivide, base_level, eye_x, eye_z, cx_c - 1, cz_c, cx_c - 1, cz_c + side_c, coarse_level)
		pos_lvl = terrain_gpu_edge_neighbour_level(cells, max_level, subdivide, base_level, eye_x, eye_z, cx_c + side_c, cz_c, cx_c + side_c, cz_c + side_c, coarse_level)
		bz := edge_id == 2 ? edge_z - 1 : edge_z
		if neg_lvl > 0 do neg_term = splitseam_corner_terminal_level(cells, max_level, subdivide, base_level, eye_x, eye_z, cx_c, edge_z, cx_c, bz, coarse_level)
		if pos_lvl > 0 do pos_term = splitseam_corner_terminal_level(cells, max_level, subdivide, base_level, eye_x, eye_z, cx_c + side_c, edge_z, cx_c + side_c - 1, bz, coarse_level)
	}
	return
}

@(private)
splitseam_pack_corner_meta :: proc(imm, term: int) -> u32 {
	return u32(imm & 0xF) | (u32(term & 0xF) << 4)
}

@(private)
splitseam_pack_meta :: proc(neg_lvl, pos_lvl, neg_term, pos_term, sub_a, sub_b, c_along0, c_side, c_sub_side, coarse_level, cap_level: int) -> u32 {
	n, p, nt, pt := neg_lvl, pos_lvl, neg_term, pos_term
	if coarse_level > cap_level {
		if sub_a >= c_along0 + c_sub_side { n = 0; nt = 0 }
		if sub_b <= c_along0 + c_side - c_sub_side { p = 0; pt = 0 }
	}
	return splitseam_pack_corner_meta(n, nt) | (splitseam_pack_corner_meta(p, pt) << 8)
}

@(private)
Splitseam_Ctx :: struct {
	neg, pos, c0, cs, ss: int
}

@(private)
splitseam_collect_gpu_chunks :: proc(
	clip: ^Terrain_Clip_State, cells, max_level: int,
	subdivide: f32, base_level: int, eye_x, eye_z: f32, view_cells: f32, cap_level: int,
) -> [dynamic]Splitseam_Chunk {
	out := make([dynamic]Splitseam_Chunk)
	for l in base_level ..= max_level {
		node_x0, node_z0, sub, _ := terrain_gpu_node_range(cells, l, subdivide, view_cells, eye_x, eye_z)
		side := int(TERRAIN_CHUNK_QUADS) << uint(l)
		split, segments := terrain_chunk_split(l, cap_level)
		sub_side := segments << uint(l)
		for jz in 0 ..< sub {
			for jx in 0 ..< sub {
				ix := node_x0 + jx
				iz := node_z0 + jz
				ox := ix * side
				oz := iz * side
				if ox >= cells || oz >= cells do continue
				if !terrain_gpu_node_is_leaf(l, ix, iz, eye_x, eye_z, subdivide, max_level, base_level) do continue
				if view_cells > 0 && terrain_square_dist(eye_x, eye_z, f32(ox), f32(oz), f32(side)) > view_cells * 1.1 do continue
				enx := terrain_gpu_edge_neighbour_level(cells, max_level, subdivide, base_level, eye_x, eye_z, ox - 1, oz, ox - 1, oz + side, l)
				epx := terrain_gpu_edge_neighbour_level(cells, max_level, subdivide, base_level, eye_x, eye_z, ox + side, oz, ox + side, oz + side, l)
				enz := terrain_gpu_edge_neighbour_level(cells, max_level, subdivide, base_level, eye_x, eye_z, ox, oz - 1, ox + side, oz - 1, l)
				epz := terrain_gpu_edge_neighbour_level(cells, max_level, subdivide, base_level, eye_x, eye_z, ox, oz + side, ox + side, oz + side, l)
				enx_n, enx_p, enx_nt, enx_pt, enx_c0, enx_cs, enx_ss: int
				epx_n, epx_p, epx_nt, epx_pt, epx_c0, epx_cs, epx_ss: int
				enz_n, enz_p, enz_nt, enz_pt, enz_c0, enz_cs, enz_ss: int
				epz_n, epz_p, epz_nt, epz_pt, epz_c0, epz_cs, epz_ss: int
				if enx > 0 do enx_n, enx_p, enx_nt, enx_pt, enx_c0, enx_cs, enx_ss = splitseam_gpu_perp_context(cells, max_level, subdivide, base_level, eye_x, eye_z, 0, ox, oz, side, enx, cap_level)
				if epx > 0 do epx_n, epx_p, epx_nt, epx_pt, epx_c0, epx_cs, epx_ss = splitseam_gpu_perp_context(cells, max_level, subdivide, base_level, eye_x, eye_z, 1, ox, oz, side, epx, cap_level)
				if enz > 0 do enz_n, enz_p, enz_nt, enz_pt, enz_c0, enz_cs, enz_ss = splitseam_gpu_perp_context(cells, max_level, subdivide, base_level, eye_x, eye_z, 2, ox, oz, side, enz, cap_level)
				if epz > 0 do epz_n, epz_p, epz_nt, epz_pt, epz_c0, epz_cs, epz_ss = splitseam_gpu_perp_context(cells, max_level, subdivide, base_level, eye_x, eye_z, 3, ox, oz, side, epz, cap_level)
				for sz_i in 0 ..< split {
					for sx_i in 0 ..< split {
						sox := ox + sx_i * sub_side
						soz := oz + sz_i * sub_side
						if sox >= cells || soz >= cells do continue
						sub_enx := (sx_i == 0) ? enx : 0
						sub_epx := (sx_i == split - 1) ? epx : 0
						sub_enz := (sz_i == 0) ? enz : 0
						sub_epz := (sz_i == split - 1) ? epz : 0
						meta_enx := sub_enx != 0 ? splitseam_pack_meta(enx_n, enx_p, enx_nt, enx_pt, soz, soz + sub_side, enx_c0, enx_cs, enx_ss, enx, cap_level) : 0
						meta_epx := sub_epx != 0 ? splitseam_pack_meta(epx_n, epx_p, epx_nt, epx_pt, soz, soz + sub_side, epx_c0, epx_cs, epx_ss, epx, cap_level) : 0
						meta_enz := sub_enz != 0 ? splitseam_pack_meta(enz_n, enz_p, enz_nt, enz_pt, sox, sox + sub_side, enz_c0, enz_cs, enz_ss, enz, cap_level) : 0
						meta_epz := sub_epz != 0 ? splitseam_pack_meta(epz_n, epz_p, epz_nt, epz_pt, sox, sox + sub_side, epz_c0, epz_cs, epz_ss, epz, cap_level) : 0
						append(&out, Splitseam_Chunk {
							coord    = {sox, soz},
							size     = sub_side,
							step     = 1 << uint(l),
							segments = segments,
							edges_x  = u32(sub_enx) | (u32(sub_epx) << 8),
							edges_z  = u32(sub_enz) | (u32(sub_epz) << 8),
							meta_x   = meta_enx | (meta_epx << 16),
							meta_z   = meta_enz | (meta_epz << 16),
							page     = {i32(clip.gpu_offset[l]), 0, 0, i32(clip.gpu_width[l])},
							level    = l,
						})
					}
				}
			}
		}
	}
	return out
}

@(private)
splitseam_chunk_at :: proc(chunks: []Splitseam_Chunk, cx, cz: int) -> ^Splitseam_Chunk {
	for &c in chunks {
		if cx >= c.coord[0] && cx < c.coord[0] + c.size &&
		   cz >= c.coord[1] && cz < c.coord[1] + c.size {
			return &c
		}
	}
	return nil
}

@(test)
terrain_split_chunks_watertight :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(1280)
	desc, heights := testclip_desc(cells, 1, testseam_curve)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")

	state := &TERRAIN_MESHES[0]
	sync.mutex_lock(&state.lock)
	defer sync.mutex_unlock(&state.lock)
	clip := &state.clip
	req := Terrain_Clip_Request {
		heights       = state.heights,
		cells         = int(state.cells),
		cell_size     = state.cell_size,
		origin        = state.origin,
		revision      = state.revision,
		eye_x         = 640,
		eye_z         = 640,
		view_distance = 0,
		generation    = state.clip_generation + 1,
		prev          = state.clip,
	}
	testing.expect(t, terrain_clip_build_pyramid(clip, &req, int(state.cells)), "pyramid")

	max_level := int(clip.gpu_max_level)
	subdivide := f32(0.125)
	base_level := 2
	view_cells := f32(2560)
	cap_level := terrain_chunk_max_level(int(cells), view_cells, 2, 0, max_level)
	testing.expectf(t, cap_level < max_level, "expected split levels (cap %d max %d)", cap_level, max_level)

	cases := [][2]f32 {
		{640, 640},
		{640, 768},
		{620.5, 655.25},
		{700, 500},
		{300, 900},
		{513, 641},
		{777, 333},
		{1000, 1000},
		{0, 760},
		{40, 760},
		{1, 800},
		{960, 1160},
		{1080, 1160},
	}
	for eye in cases {
		chunks := splitseam_collect_gpu_chunks(clip, int(cells), max_level, subdivide, base_level, eye[0], eye[1], view_cells, cap_level)
		defer delete(chunks)

		checked := 0
		worst: f32 = 0
		for &fa in chunks {
			fnode := splitseam_node(fa)
			cols := fa.segments + 1
			for side in 0 ..< 4 {
				for j in 0 ..= fa.segments {
					gx, gz: int
					switch side {
					case 0: gx, gz = fa.coord[0] + fa.size, fa.coord[1] + j * fa.step
					case 1: gx, gz = fa.coord[0], fa.coord[1] + j * fa.step
					case 2: gx, gz = fa.coord[0] + j * fa.step, fa.coord[1] + fa.size
					case:   gx, gz = fa.coord[0] + j * fa.step, fa.coord[1]
					}
					if gx < 0 || gz < 0 || gx > int(cells) || gz > int(cells) do continue
					px, pz: int
					switch side {
					case 0: px, pz = fa.coord[0] + fa.size, clamp(gz, fa.coord[1], fa.coord[1] + fa.size - 1)
					case 1: px, pz = fa.coord[0] - 1, clamp(gz, fa.coord[1], fa.coord[1] + fa.size - 1)
					case 2: px, pz = clamp(gx, fa.coord[0], fa.coord[0] + fa.size - 1), fa.coord[1] + fa.size
					case:   px, pz = clamp(gx, fa.coord[0], fa.coord[0] + fa.size - 1), fa.coord[1] - 1
					}
					if px < 0 || pz < 0 || px >= int(cells) || pz >= int(cells) do continue
					nb := splitseam_chunk_at(chunks[:], px, pz)
					if nb == nil || nb == &fa || nb.step <= fa.step do continue

					fv := testterrain_vertex(fnode, clip.blocks, int(fa.page[3]), 1, {0, 0}, eye, subdivide,
						testterrain_vid_at(fnode, f32(gx), f32(gz)))

					nnode := splitseam_node(nb^)
					ncols := nb.segments + 1
					step := nb.step
					base_coord := side <= 1 ? nb.coord[1] : nb.coord[0]
					along := side <= 1 ? int(math.floor(fv[2] + 0.5)) : int(math.floor(fv[0] + 0.5))
					k0 := clamp((along - base_coord) / step, 0, nb.segments)
					k1 := min(k0 + 1, nb.segments)
					c0, c1: [3]f32
					if side <= 1 {
						i_nb := side == 0 ? 0 : nb.segments
						c0 = testterrain_vertex(nnode, clip.blocks, int(nb.page[3]), 1, {0, 0}, eye, subdivide, u32(k0*(ncols) + i_nb))
						c1 = testterrain_vertex(nnode, clip.blocks, int(nb.page[3]), 1, {0, 0}, eye, subdivide, u32(k1*(ncols) + i_nb))
					} else {
						j_nb := side == 2 ? 0 : nb.segments
						c0 = testterrain_vertex(nnode, clip.blocks, int(nb.page[3]), 1, {0, 0}, eye, subdivide, u32(j_nb*(ncols) + k0))
						c1 = testterrain_vertex(nnode, clip.blocks, int(nb.page[3]), 1, {0, 0}, eye, subdivide, u32(j_nb*(ncols) + k1))
					}
					tt := k1 > k0 ? f32(along - (base_coord + k0*step)) / f32(step) : f32(0)
					cy := c0[1]*(1-tt) + c1[1]*tt
					d := abs(fv[1] - cy)
					checked += 1
					if d > worst {
						worst = d
						testing.expectf(t, d < 1e-3,
							"SPLIT SEAM eye %v side %d cell(%d,%d) fine_lvl %d seg %d edges x%#x z%#x fine_y %v coarse_lvl %d seg %d coord(%d,%d) coarse_y %v d %v",
							eye, side, gx, gz, fa.level, fa.segments, fa.edges_x, fa.edges_z, fv[1],
							nb.level, nb.segments, nb.coord[0], nb.coord[1], cy, d)
					}
				}
			}
		}
		testing.expectf(t, checked > 0, "eye %v: no seams checked", eye)
		testing.expectf(t, worst < 1e-3, "eye %v: worst %v", eye, worst)
	}
}

// Same-level adjacent chunks share world vertices; every such vertex must render
// identically from both chunks, even when one chunk's corner lies inside a weld
// band from a different (coarse) neighbour on its perpendicular edge.
@(test)
terrain_split_chunks_same_level_watertight :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(1280)
	desc, heights := testclip_desc(cells, 1, testseam_curve)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")

	state := &TERRAIN_MESHES[0]
	sync.mutex_lock(&state.lock)
	defer sync.mutex_unlock(&state.lock)
	clip := &state.clip
	req := Terrain_Clip_Request {
		heights       = state.heights,
		cells         = int(state.cells),
		cell_size     = state.cell_size,
		origin        = state.origin,
		revision      = state.revision,
		eye_x         = 640,
		eye_z         = 640,
		view_distance = 0,
		generation    = state.clip_generation + 1,
		prev          = state.clip,
	}
	testing.expect(t, terrain_clip_build_pyramid(clip, &req, int(state.cells)), "pyramid")

	max_level := int(clip.gpu_max_level)
	subdivide := f32(0.125)
	base_level := 2
	view_cells := f32(2560)
	cap_level := terrain_chunk_max_level(int(cells), view_cells, 2, 0, max_level)
	cases := [][2]f32 {
		{640, 640},
		{640, 768},
		{620.5, 655.25},
		{700, 500},
		{300, 900},
		{513, 641},
		{777, 333},
		{1000, 1000},
		{0, 760},
		{40, 760},
		{1, 800},
		{960, 1160},
		{1080, 1160},
	}
	for eye in cases {
		chunks := splitseam_collect_gpu_chunks(clip, int(cells), max_level, subdivide, base_level, eye[0], eye[1], view_cells, cap_level)
		defer delete(chunks)
		worst: f32 = 0
		checked := 0
		for &fa in chunks {
			fnode := splitseam_node(fa)
			for side in 0 ..< 4 {
				for j in 0 ..= fa.segments {
					gx, gz: int
					switch side {
					case 0: gx, gz = fa.coord[0] + fa.size, fa.coord[1] + j * fa.step
					case 1: gx, gz = fa.coord[0], fa.coord[1] + j * fa.step
					case 2: gx, gz = fa.coord[0] + j * fa.step, fa.coord[1] + fa.size
					case:   gx, gz = fa.coord[0] + j * fa.step, fa.coord[1]
					}
					if gx < 0 || gz < 0 || gx > int(cells) || gz > int(cells) do continue
					px, pz: int
					switch side {
					case 0: px, pz = fa.coord[0] + fa.size, clamp(gz, fa.coord[1], fa.coord[1] + fa.size - 1)
					case 1: px, pz = fa.coord[0] - 1, clamp(gz, fa.coord[1], fa.coord[1] + fa.size - 1)
					case 2: px, pz = clamp(gx, fa.coord[0], fa.coord[0] + fa.size - 1), fa.coord[1] + fa.size
					case:   px, pz = clamp(gx, fa.coord[0], fa.coord[0] + fa.size - 1), fa.coord[1] - 1
					}
					if px < 0 || pz < 0 || px >= int(cells) || pz >= int(cells) do continue
					nb := splitseam_chunk_at(chunks[:], px, pz)
					if nb == nil || nb == &fa || nb.step != fa.step do continue
					fv := testterrain_vertex(fnode, clip.blocks, int(fa.page[3]), 1, {0, 0}, eye, subdivide,
						testterrain_vid_at(fnode, f32(gx), f32(gz)))
					nnode := splitseam_node(nb^)
					nv := testterrain_vertex(nnode, clip.blocks, int(nb.page[3]), 1, {0, 0}, eye, subdivide,
						testterrain_vid_at(nnode, f32(gx), f32(gz)))
					d := abs(fv[1] - nv[1])
					checked += 1
					if d > worst {
						worst = d
						testing.expectf(t, d < 1e-3,
							"SAME-LEVEL SEAM eye %v side %d cell(%d,%d) chunk(%d,%d) lvl %d y %v edges x%#x z%#x vs chunk(%d,%d) y %v edges x%#x z%#x d %v",
							eye, side, gx, gz, fa.coord[0], fa.coord[1], fa.level, fv[1], fa.edges_x, fa.edges_z,
							nb.coord[0], nb.coord[1], nv[1], nb.edges_x, nb.edges_z, d)
					}
				}
			}
		}
		testing.expectf(t, checked > 0, "eye %v: no same-level seams checked", eye)
		testing.expectf(t, worst < 1e-3, "eye %v: same-level worst %v", eye, worst)
	}
}
