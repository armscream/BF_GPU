// Terrain LOD seam regression.
//
// Reconstructs the rendered terrain boundary vertices on a *curved* height field
// and checks that every fine boundary vertex lies on its coarse neighbour's
// actually rendered edge (the neighbour's boundary vertices after that chunk's own
// welds). The neighbour is found per-vertex, so a partially covered edge (view
// cutoff / hysteresis survival) is caught rather than hidden by an edge-midpoint
// probe. A linear test field would hide chord error; this uses a quadratic field
// so the static height weld has real work to do. The cases walk the camera in
// sub-cell steps and use real view distances, exercising block rolling and the
// cell-gated quadtree rebuild.

package BF_GPU

import "core:fmt"
import "core:math"
import "core:sync"
import "core:testing"

// The vertex shader snaps a welded boundary vertex onto the coarser neighbour's
// lattice along the edge (Terrain.vert). That makes every fine edge segment share
// endpoints with a coarse segment, so both sides rasterize the exact same line and
// the FP T-junction hairline cannot open. This pins the property the snap relies on:
// the snapped coordinate is on the coarse lattice, stays monotonic, and consecutive
// fine vertices differ by either 0 or exactly one coarse step (never more, so a fine
// segment never spans two coarse segments and cuts a corner).
@(private)
testseam_snap :: proc(along, coarse_step: f32) -> f32 {
	return math.floor(along / coarse_step + 0.5) * coarse_step
}

@(test)
terrain_weld_snap_collapses_to_coarse_lattice :: proc(t: ^testing.T) {
	q := f32(TERRAIN_CHUNK_QUADS)
	for coarse_step in ([]f32{2, 4, 8}) {
		prev := f32(0)
		for k in 0 ..= int(q) {
			s := testseam_snap(f32(k), coarse_step)
			// On the coarse lattice.
			r := math.round(s / coarse_step)
			testing.expectf(t, abs(s - r * coarse_step) < 1e-4, "step %v k %d: %v off lattice", coarse_step, k, s)
			// Ends stay put (chunk corners are already coarse-lattice points).
			if k == 0 || k == int(q) {
				testing.expectf(t, abs(s - f32(k)) < 1e-4, "step %v: endpoint %d moved to %v", coarse_step, k, s)
			}
			// Monotonic and never more than one coarse step between neighbours.
			if k > 0 {
				d := s - prev
				testing.expectf(t, d >= -1e-4, "step %v k %d: not monotonic (%v -> %v)", coarse_step, k, prev, s)
				testing.expectf(t, d <= coarse_step + 1e-4, "step %v k %d: jumped %v cells (> %v)", coarse_step, k, d, coarse_step)
			}
			prev = s
		}
	}
}

// A fine chunk at a corner where three LOD levels meet: its +X edge abuts a
// one-level-coarser chunk, and that chunk's -Z corner welds further onto a
// two-level-coarser chunk. The on-edge weld must follow that chain, or the corner
// opens a single-pixel crack (Terrain.vert primary + coarser-secondary blend).
@(test)
terrain_weld_three_level_corner_watertight :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(256)
	desc, heights := testclip_desc(cells, 1, testseam_curve)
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
		eye_x         = state.origin.x + 96,
		eye_z         = state.origin.z + 96,
		view_distance = 0,
		generation    = state.clip_generation + 1,
		prev          = state.clip,
	}
	testing.expect(t, terrain_clip_build_pyramid(clip, &req, int(state.cells)), "pyramid")

	q := TERRAIN_CHUNK_QUADS
	// F: level 0 on [32,64]x[128,160] (step 1). +X neighbour C1: level 1 (step 2).
	// -Z neighbour C2: level 2 (step 4). C1's -Z corner welds onto C2.
	f := Terrain_Node {
		gp    = {32, 128, 32, 32},
		grid  = {1, f32(q + 1), f32(q + 1), 0},
		morph = {0, 2, 4, 0},
		page  = {f32(clip.gpu_offset[0]), 0, 0, f32(clip.gpu_width[0])},
	}
	c1 := Terrain_Node {
		gp    = {64, 128, 64, 64},
		grid  = {2, f32(q + 1), f32(q + 1), 0},
		morph = {0, 0, 4, 0},
		page  = {f32(clip.gpu_offset[1]), 0, 0, f32(clip.gpu_width[1])},
	}
	eye := [2]f32{96, 96}
	subdivide := f32(TERRAIN_LOD_SUBDIVIDE)
	w_f := int(clip.gpu_width[0])
	w_c := int(clip.gpu_width[1])

	// F's +X edge snaps onto C1's lattice (step 2); sample those same Z so the two
	// chunks' vertices are the same world point and only the height is compared.
	worst: f32 = 0
	old_worst: f32 = 0
	for k in 0 ..= q / 2 {
		z := f32(128 + 2 * k)
		vid_f := u32((2 * k) * (q + 1) + q) // F +X column, row 2k (Z = 128 + 2k)
		vid_c := u32(k * (q + 1))            // C1 -X column, row k (Z = 128 + 2k)
		fy := testterrain_vertex(f, clip.blocks, w_f, 1, {0, 0}, eye, subdivide, vid_f)[1]
		cy := testterrain_vertex(c1, clip.blocks, w_c, 1, {0, 0}, eye, subdivide, vid_c)[1]
		worst = max(worst, abs(fy - cy))

		// The on-edge (+X) weld alone, without the coarser-perpendicular blend, is what
		// the pre-fix code targeted at a corner.
		old := testterrain_weld_x(clip.blocks, int(f.page[0]), w_f, 0, 0, 1, 64, z, 2, f32(2 * q), eye, subdivide)
		old_worst = max(old_worst, abs(old - cy))
	}
	testing.expectf(t, worst < 1e-3, "three-level corner crack: worst %v", worst)
	// The chain matters: without the coarser-secondary blend the corner would crack.
	testing.expectf(t, old_worst > 1e-3, "test is not exercising the chain (old_worst %v)", old_worst)
}

@(private)
testseam_curve :: proc(width, x, z: int) -> f32 {
	fx := f32(x)
	fz := f32(z)
	return fx*fx*0.01 + fz*fz*0.007 + fx*fz*0.003
}

@(private)
testseam_edge_step :: proc(packed: u32, shift: u32) -> f32 {
	lvl := (packed >> shift) & 0xFF
	return lvl > 0 ? f32(u32(1) << lvl) : 0
}

@(private)
testseam_node_of :: proc(c: ^Terrain_Cull_Chunk) -> Terrain_Node {
	q := f32(TERRAIN_CHUNK_QUADS + 1)
	// The chunk packs its level block's physical ring offsets into the high 16 bits
	// of the edge words; mirror TerrainCull.comp's grid.w packing.
	ring_x := f32((c.edges_x >> 16) & 0xFFFF)
	ring_z := f32((c.edges_z >> 16) & 0xFFFF)
	ring_packed := ring_x + ring_z * f32(c.page[3])
	return Terrain_Node {
		gp    = {f32(c.coord[0]), f32(c.coord[1]), f32(c.size[0]), f32(c.size[1])},
		grid  = {f32(c.step), q, q, ring_packed},
		morph = {
			testseam_edge_step(c.edges_x, 0),
			testseam_edge_step(c.edges_x, 8),
			testseam_edge_step(c.edges_z, 0),
			testseam_edge_step(c.edges_z, 8),
		},
		page  = {f32(c.page[0]), f32(c.page[1]), f32(c.page[2]), f32(c.page[3])},
	}
}

// Rendered Y of the coarse chunk's edge, interpolated between its two actual
// rendered boundary vertices (so corner welds and the height-only morph are
// included).
@(private)
testseam_coarse_edge_y :: proc(
	clip: ^Terrain_Clip_State,
	nb: ^Terrain_Cull_Chunk,
	side: int,
	along: f32,
	eye: [2]f32,
	subdivide: f32,
) -> f32 {
	q := int(TERRAIN_CHUNK_QUADS)
	node := testseam_node_of(nb)
	step := f32(nb.step)
	base_coord := side <= 1 ? f32(nb.coord[1]) : f32(nb.coord[0])
	k0 := clamp(int(math.floor((along - base_coord) / step)), 0, q)
	k1 := clamp(k0 + 1, 0, q)
	c0, c1: [3]f32
	if side <= 1 {
		i_nb := side == 0 ? 0 : q
		c0 = testterrain_vertex(node, clip.blocks, int(TERRAIN_CLIP_WIDTH), 1, {0, 0}, eye, subdivide, u32(k0*(q+1) + i_nb))
		c1 = testterrain_vertex(node, clip.blocks, int(TERRAIN_CLIP_WIDTH), 1, {0, 0}, eye, subdivide, u32(k1*(q+1) + i_nb))
	} else {
		j_nb := side == 2 ? 0 : q
		c0 = testterrain_vertex(node, clip.blocks, int(TERRAIN_CLIP_WIDTH), 1, {0, 0}, eye, subdivide, u32(j_nb*(q+1) + k0))
		c1 = testterrain_vertex(node, clip.blocks, int(TERRAIN_CLIP_WIDTH), 1, {0, 0}, eye, subdivide, u32(j_nb*(q+1) + k1))
	}
	t := k1 > k0 ? (along - (base_coord + f32(k0)*step)) / step : f32(0)
	return c0[1]*(1-t) + c1[1]*t
}

// Every fine boundary vertex must lie on the edge the coarser neighbour actually
// draws. Runs on curved terrain, with the camera both centred and near node
// corners, unlimited and real view distances.
@(test)
terrain_seam_vertices_watertight_curved :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(1024)
	desc, heights := testclip_desc(cells, 1, testseam_curve)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")

	q := int(TERRAIN_CHUNK_QUADS)
	Case :: struct {
		eye:  [2]f32,
		view: f32,
	}
	cases := []Case {
		{{512, 512}, 0},
		{{502, 502}, 0},
		{{512, 512}, 400},
		{{512, 512}, 250},
		{{480.7, 481.3}, 300},
		{{531.6, 527.9}, 220},
		{{500.2, 512.7}, 500},
	}
	for c in cases {
		terrain_clip_update_at(0, c.eye[0], c.eye[1], c.view)

		sync.mutex_lock(&TERRAIN_MESHES[0].lock)
		clip := &TERRAIN_MESHES[0].clip
		checked := 0
		worst: f32 = 0
		for a in 0 ..< int(clip.chunk_count) {
			fa := &clip.chunks[a]
			cx0 := int(fa.coord[0])
			cz0 := int(fa.coord[1])
			sx := int(fa.size[0])
			szz := int(fa.size[1])
			fnode := testseam_node_of(fa)
			for side in 0 ..< 4 {
				for j in 0 ..= q {
					gx, gz: int
					switch side {
					case 0: gx, gz = cx0 + sx, cz0 + j*int(fa.step)
					case 1: gx, gz = cx0, cz0 + j*int(fa.step)
					case 2: gx, gz = cx0 + j*int(fa.step), cz0 + szz
					case:   gx, gz = cx0 + j*int(fa.step), cz0
					}
					if gx < 0 || gz < 0 || gx > int(cells) || gz > int(cells) do continue

					// The chunk covering the cell just outside this edge vertex.
					px, pz: int
					switch side {
					case 0: px, pz = cx0 + sx, clamp(gz, cz0, cz0 + szz - 1)
					case 1: px, pz = cx0 - 1, clamp(gz, cz0, cz0 + szz - 1)
					case 2: px, pz = clamp(gx, cx0, cx0 + sx - 1), cz0 + szz
					case:   px, pz = clamp(gx, cx0, cx0 + sx - 1), cz0 - 1
					}
					if px < 0 || pz < 0 || px >= int(cells) || pz >= int(cells) do continue
					nb := testclip_chunk_at(clip, px, pz)
					if nb == nil || nb == fa || nb.step <= fa.step do continue

					fp := testterrain_vertex(fnode, clip.blocks, int(TERRAIN_CLIP_WIDTH), 1, {0, 0}, c.eye, TERRAIN_LOD_SUBDIVIDE_RUNTIME, testterrain_vid_at(fnode, f32(gx), f32(gz)))
					along := side <= 1 ? f32(gz) : f32(gx)
					cy := testseam_coarse_edge_y(clip, nb, side, along, c.eye, TERRAIN_LOD_SUBDIVIDE_RUNTIME)
					d := abs(fp[1] - cy)
					checked += 1
					if d > worst do worst = d
					if d > 1e-3 {
						testing.expectf(t, false,
							"SEAM CRACK eye %v view %v side %d cell(%d,%d) fine_y %v coarse_edge_y %v fine_step %d coarse_step %d fine_edges x%#x z%#x",
							c.eye, c.view, side, gx, gz, fp[1], cy, fa.step, nb.step, fa.edges_x, fa.edges_z,
						)
						sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
						return
					}
				}
			}
		}
		sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
		testing.expectf(t, checked > 0, "case %v: no seams checked", c)
		testing.expectf(t, worst < 1e-3, "case %v: seam crack %.6f", c, worst)
	}
}

// Every chunk's cull AABB must enclose its *rendered* vertices, not just the
// samples inside its own footprint: a welded edge interpolates coarse-lattice
// samples that can sit outside the leaf, so a bounds scan over the leaf's own
// (q+1)^2 samples can be too tight. A too-tight AABB lets the GPU frustum cull
// reject a visible chunk, which shows as a chunk gap that flickers with camera
// motion. This walks the real build over curved terrain and reconstructs every
// rendered vertex with the same math the vertex shader uses.
@(test)
terrain_chunk_aabb_contains_rendered_vertices :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(1024)
	desc, heights := testclip_desc(cells, 1, testseam_curve)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")

	q := int(TERRAIN_CHUNK_QUADS)
	verts := (q + 1) * (q + 1)
	cases := [][3]f32 {
		{512, 512, 0},
		{512, 512, 400},
		{480.7, 481.3, 300},
		{531.6, 527.9, 220},
		{300, 700, 500},
	}
	worst_over: f32 = 0
	for c in cases {
		terrain_clip_update_at(0, c.x, c.y, c.z)

		sync.mutex_lock(&TERRAIN_MESHES[0].lock)
		clip := &TERRAIN_MESHES[0].clip
		for i in 0 ..< int(clip.chunk_count) {
			chunk := &clip.chunks[i]
			node := testseam_node_of(chunk)
			rendered_min := f32(1e30)
			rendered_max := f32(-1e30)
			for v in 0 ..< verts {
				p := testterrain_vertex(node, clip.blocks, int(TERRAIN_CLIP_WIDTH), 1, {0, 0}, {c.x, c.y}, TERRAIN_LOD_SUBDIVIDE_RUNTIME, u32(v))
				rendered_min = min(rendered_min, p[1])
				rendered_max = max(rendered_max, p[1])
			}
			over := max(chunk.min_y - rendered_min, rendered_max - chunk.max_y)
			if over > worst_over do worst_over = over
			testing.expectf(
				t, over <= 1e-3,
				"chunk %d level step %d coord (%d,%d): aabb [%v,%v] misses rendered [%v,%v] by %v",
				i, chunk.step, chunk.coord.x, chunk.coord.y,
				chunk.min_y, chunk.max_y, rendered_min, rendered_max, over,
			)
		}
		sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
	}
}
// A single cell crossing must not re-tessellate a large fraction of the terrain.
// The editor rebuild is cell-gated, so at ~12 m/s with 1 m cells a crossing is
// every few frames; if one crossing flips tens of chunks the surface visibly
// pops (the reported "hitching"), and every flipped chunk is also a fresh weld.
// This walks the camera one world cell at a time and measures the chunk-count
// delta per crossing on the production 800-cell non-uniform world.
@(test)
terrain_cell_crossing_tessellation_delta_bounded :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(800)
	desc, heights := testclip_desc(cells, 1, testseam_curve)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")

	prev := u32(0)
	worst := 0
	crossings := 0
	total_delta := 0
	steps := 300
	// ~12 m/s at 60 fps is 0.2 cells/frame; step a whole cell at a time so each
	// iteration is a real rebuild (the gate is the integer centre cell).
	for s in 0 ..< steps {
		eye_x := 200 + f32(s)
		terrain_clip_update_at(0, eye_x, 400, 0)
		sync.mutex_lock(&TERRAIN_MESHES[0].lock)
		cc := TERRAIN_MESHES[0].clip.chunk_count
		sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
		if prev != 0 && cc != prev {
			crossings += 1
			d := abs(int(cc) - int(prev))
			total_delta += d
			if d > worst do worst = d
		}
		prev = cc
	}
	avg: f32 = crossings > 0 ? f32(total_delta) / f32(crossings) : 0
	fmt.printfln("[churn] steps=%d crossings=%d worst_delta=%d avg_delta=%.2f", steps, crossings, worst, avg)
	testing.expectf(t, crossings > 0, "no crossings measured")
	// Balance amplifies a flip into a graded cascade; a cell crossing currently
	// changes <= 9 chunks on the 800-cell world (3 without balance). This is the
	// discrete-LOD pop budget: it is the visible "hitch" and only a geomorph (or
	// larger hysteresis) reduces it. Guard against regressions past the bound.
	testing.expectf(t, worst <= 12, "one cell crossing changed %d chunks (churn; causes popping)", worst)
}
// A deeper jump makes the static weld span a wide band and pull the fine edge
// onto a much coarser chord, which reads as a large transient notch at the LOD
// boundary. The distance selector alone does not guarantee this (hysteresis can
// hold a coarse leaf beside a finer region), so terrain_clip_balance enforces it.
@(test)
terrain_neighbour_levels_differ_by_at_most_one :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(1024)
	desc, heights := testclip_desc(cells, 1, testclip_flat)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")
	max_level := terrain_clip_max_level_for_cells(int(cells))

	for step in 0 ..< 24 {
		eye := [2]f32 { 300 + f32(step) * 9.7, 300 + f32(step) * 7.3 }
		terrain_clip_update_at(0, eye[0], eye[1], 0)

		sync.mutex_lock(&TERRAIN_MESHES[0].lock)
		clip := &TERRAIN_MESHES[0].clip
		worst := 0
		for i in 0 ..< int(clip.chunk_count) {
			c := &clip.chunks[i]
			lvl := 0
			for s := c.step; s > 1; s >>= 1 do lvl += 1
			cx0 := int(c.coord[0])
			cz0 := int(c.coord[1])
			sx := int(c.size[0])
			szz := int(c.size[1])
			for side in 0 ..< 4 {
				for k in 0 ..< 4 {
					t8 := 2 * k + 1
					px, pz: int
					switch side {
					case 0: px, pz = cx0 + sx, cz0 + szz*t8/8
					case 1: px, pz = cx0 - 1, cz0 + szz*t8/8
					case 2: px, pz = cx0 + sx*t8/8, cz0 + szz
					case:   px, pz = cx0 + sx*t8/8, cz0 - 1
					}
					if px < 0 || pz < 0 || px >= int(cells) || pz >= int(cells) do continue
					nl := terrain_clip_leaf_level_at_cell(clip, int(cells), px, pz, max_level)
					if nl >= 0 {
						d := nl - lvl
						if d > worst do worst = d
					}
				}
			}
		}
		sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
		testing.expectf(t, worst <= 1, "eye %v: neighbour differs by %d levels", eye, worst)
	}
}

// The stateless GPU leaf predicate is not restricted/balanced like the CPU build
// (terrain_clip_balance), so a leaf can border a neighbour a few levels coarser.
// TerrainBuild.comp keeps the tight AABB (and only falls back to the whole-level
// range) up to TERRAIN_AABB_MAX_IMBALANCE levels of that difference, because the
// per-node scan's TERRAIN_MORPH_SCAN_MARGIN covers one coarse step per level of
// imbalance. This pins that bound so a predicate or constant change cannot quietly
// push a node onto the unoccludable whole-level range.
@(test)
terrain_gpu_predicate_imbalance_bounded :: proc(t: ^testing.T) {
	leaf_level_at :: proc(cells, max_level, base_level: int, eye_x, eye_z, subdivide: f32, cx, cz: int) -> int {
		if cx < 0 || cz < 0 || cx >= cells || cz >= cells do return -1
		for l in 0 ..= max_level {
			a := int(TERRAIN_CHUNK_QUADS) << uint(l)
			if terrain_gpu_node_is_leaf(l, cx / a, cz / a, eye_x, eye_z, subdivide, max_level, base_level) do return l
		}
		return -1
	}

	Case :: struct {
		subdivide:  f32,
		base_level: int,
		cells:      int,
	}
	// subdivide/base_level pairs include the project's rendered settings
	// (lod_bias -2 => subdivide 0.125, base level 2) plus the slider extremes.
	cases := []Case {
		{0.5, 0, 1280},
		{0.125, 2, 1280},
		{0.25, 1, 1280},
		{2.0, 0, 1280},
		{0.125, 2, 4096},
		{2.0, 0, 4096},
	}
	for c in cases {
		max_level := terrain_clip_max_level_for_cells(c.cells)
		span := f32(c.cells)
		worst_coarse := 0
		grid_n := 12
		for gi in 0 ..= grid_n {
			for gj in 0 ..= grid_n {
				eye := [2]f32 {
					-0.3 * span + f32(gi) * (1.6 * span / f32(grid_n)),
					-0.3 * span + f32(gj) * (1.6 * span / f32(grid_n)),
				}
				for l in 0 ..= max_level {
					side := int(TERRAIN_CHUNK_QUADS) << uint(l)
					n_axis := (c.cells + side - 1) / side
					for iz in 0 ..< n_axis {
						for ix in 0 ..< n_axis {
							if !terrain_gpu_node_is_leaf(l, ix, iz, eye[0], eye[1], c.subdivide, max_level, c.base_level) do continue
							ox := ix * side
							oz := iz * side
							if ox >= c.cells || oz >= c.cells do continue
							for k in 0 ..< 4 {
								tt := 2 * k + 1
								px, pz: int
								switch k {
								case 0: px, pz = ox + side, oz + side*tt/8
								case 1: px, pz = ox - 1, oz + side*tt/8
								case 2: px, pz = ox + side*tt/8, oz + side
								case: px, pz = ox + side*tt/8, oz - 1
								}
								nl := leaf_level_at(c.cells, max_level, c.base_level, eye[0], eye[1], c.subdivide, px, pz)
								if nl - l > worst_coarse do worst_coarse = nl - l
							}
						}
					}
				}
			}
		}
		testing.expectf(
			t, worst_coarse <= TERRAIN_AABB_MAX_IMBALANCE,
			"sub %.3f base %d cells %d: GPU predicate left a neighbour %d levels coarser than the tight AABB scan covers",
			c.subdivide, c.base_level, c.cells, worst_coarse,
		)
	}
}
