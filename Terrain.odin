// BF_GPU/Terrain.odin
//
// Geometry clipmap terrain. The editor publishes the authored height field; the
// renderer builds a camera-centred stack of nested square grids (level 0 full,
// each coarser level a ring whose hole matches the finer level's outer square).
// Every level is split into square tiles and uploaded as one height block plus
// one cull descriptor per tile. TerrainCull.comp frustum-culls the tiles and
// emits one indirect command, node and tight AABB each; the surface pass samples
// the height blocks and morphs across level boundaries so the LOD seams are
// watertight. The authored mesh, indices and per-tile chunk lists the editor
// still produces are not consumed: the clipmap generates its own topology and
// height sampling from the single height field.

package BF_GPU

import "core:log"
import "core:math"
import "core:mem"
import "core:os"
import "core:sync"
import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"
import Core "../../Core"

// Geometry clipmap. Each level is a square grid of TERRAIN_CLIP_GRID quads at a
// doubling cell step; level 0 is a full square and every coarser level is a ring
// whose hole exactly matches the next finer level's outer square. All levels are
// centred on the camera, snapped to the finest cell, so the nested holes line up
// without a stitch band. A level's height block is a constant
// TERRAIN_CLIP_WIDTH^2 samples (grid plus a one-sample apron) at the level step.
TERRAIN_CLIP_GRID    :: 64
TERRAIN_CLIP_APRON   :: 1
TERRAIN_CLIP_WIDTH   :: TERRAIN_CLIP_GRID + 1 + 2 * TERRAIN_CLIP_APRON
TERRAIN_CLIP_SAMPLES :: TERRAIN_CLIP_WIDTH * TERRAIN_CLIP_WIDTH
// 10 levels reach 16 km radius at 1 m cells (level 9 step 512, outer 16 km).
TERRAIN_CLIP_LEVELS  :: 10

// Independent terrain instances (authored regions). Each owns a clipmap and a
// fixed-stride slice of every per-frame GPU buffer. Index 0 is the active region.
TERRAIN_MAX_INSTANCES :: Core.TERRAIN_MAX_INSTANCES

// Each clipmap level is split into TERRAIN_CLIP_TILES^2 square tiles so the cull
// gets a tight AABB per tile instead of one enormous ring bound. Coarse levels
// drop the central tile block (their hole), so a level contributes at most
// TERRAIN_CLIP_TILES^2 chunks.
TERRAIN_CLIP_TILES      :: 4
TERRAIN_CLIP_TILE_QUADS :: TERRAIN_CLIP_GRID / TERRAIN_CLIP_TILES
TERRAIN_CLIP_TILE_COLS  :: TERRAIN_CLIP_TILE_QUADS + 1
TERRAIN_CHUNK_CAP       :: TERRAIN_CLIP_TILES * TERRAIN_CLIP_TILES * TERRAIN_CLIP_LEVELS
// One shared tile topology: a TERRAIN_CLIP_TILE_QUADS^2 quad grid. Every chunk of
// every level indexes the same vertex layout.
TERRAIN_INDEX_CAP       :: TERRAIN_CLIP_TILE_QUADS * TERRAIN_CLIP_TILE_QUADS * 6

// The clipmap is centred on a coarse world quantum, not on every finest cell. A
// quantum that is a multiple of the near levels' steps (1, 2, 4, 8) leaves their
// vertex lattices invariant across a recentre, so a moving camera does not
// resample / shimmer the terrain. The camera may sit up to SNAP/2 cells off the
// centre, so the morph bands are narrowed by MORPH_PAD to keep level boundaries
// fully morphed (watertight) despite the offset.
TERRAIN_CLIP_SNAP      :: 8
TERRAIN_CLIP_MORPH_PAD :: TERRAIN_CLIP_SNAP / 2 + 1

TERRAIN_INDEX_BYTES  :: vk.DeviceSize(size_of(u32) * TERRAIN_INDEX_CAP)
TERRAIN_ARGS_BYTES   :: vk.DeviceSize(size_of(GPU_Indirect_Command) * TERRAIN_CHUNK_CAP)
TERRAIN_HEIGHT_BYTES :: vk.DeviceSize(size_of(f32) * TERRAIN_CLIP_SAMPLES * TERRAIN_CLIP_LEVELS)
TERRAIN_NODE_BYTES   :: vk.DeviceSize(size_of(Terrain_Node) * TERRAIN_CHUNK_CAP)
TERRAIN_ROOT_BYTES   :: vk.DeviceSize(size_of(Terrain_Root))

// Terrain-as-occludee. Bounds is two vec4s (min.xyz, max.xyz) so the std430
// stride matches TerrainBoundsBuffer in TerrainHzbCulling.comp.
Terrain_HZB_Bounds :: struct {
	min: [4]f32,
	max: [4]f32,
}

TERRAIN_BOUNDS_BYTES :: vk.DeviceSize(size_of(Terrain_HZB_Bounds) * TERRAIN_CHUNK_CAP)

// Terrain_Cull_Chunk is one square tile of a clipmap level: a fixed-step grid
// with the shared tile index template. `coord` is the tile's grid origin in
// cells, `size` its extent, and `segments` its quads per axis. The morph band is
// the owning level's band, so tiles of a level morph identically.
Terrain_Cull_Chunk :: struct {
	coord:       [2]i32,
	size:        [2]u32,
	min_y:       f32,
	max_y:       f32,
	first_index: u32, // index-buffer offset of the shared tile quad list (0)
	index_count: u32, // index count of the shared tile quad list
	page:        [4]i32, // level block base (float index), block grid x0, block grid z0, block width
	step:        u32,    // cells between level samples (1, 2, 4, ...)
	segments:    u32,    // quads per axis (TERRAIN_CLIP_TILE_QUADS)
	morph_low:   f32,    // morph band start (metres)
	morph_high:  f32,    // morph band end (metres)
}

TERRAIN_CHUNK_DESC_BYTES :: vk.DeviceSize(size_of(Terrain_Cull_Chunk) * TERRAIN_CHUNK_CAP)

// Per-frame GPU buffers hold one fixed-stride slice per terrain instance; the
// cull/draw push constant addresses each instance's slice by adding its offset to
// the buffer's device address, and the host uploads into the matching mapped
// offset. Index buffers are shared (the clipmap topology is identical).
TERRAIN_ARGS_TOTAL_BYTES   :: TERRAIN_ARGS_BYTES * TERRAIN_MAX_INSTANCES
TERRAIN_HEIGHT_TOTAL_BYTES :: TERRAIN_HEIGHT_BYTES * TERRAIN_MAX_INSTANCES
TERRAIN_NODE_TOTAL_BYTES   :: TERRAIN_NODE_BYTES * TERRAIN_MAX_INSTANCES
TERRAIN_ROOT_TOTAL_BYTES   :: TERRAIN_ROOT_BYTES * TERRAIN_MAX_INSTANCES
TERRAIN_CHUNK_TOTAL_BYTES  :: TERRAIN_CHUNK_DESC_BYTES * TERRAIN_MAX_INSTANCES
TERRAIN_BOUNDS_TOTAL_BYTES :: TERRAIN_BOUNDS_BYTES * TERRAIN_MAX_INSTANCES
TERRAIN_COUNT_TOTAL_BYTES  :: vk.DeviceSize(size_of(u32) * TERRAIN_MAX_INSTANCES)

// The GLSL std430 mirror (TerrainCull.comp) aligns the ivec4 page field to 16
// bytes; keep the Odin size at that boundary so array strides match.
#assert(size_of(Terrain_Cull_Chunk) == 64)

// The clipmap cull push constant: frame context plus the pointers the cull writes
// and the per-frame camera/origin constants. No LOD selection or adjacency state:
// every level carries its own fixed step and morph band.
PC_Terrain_Cull :: struct {
	frame_global_context_buffer_addr: u64,
	chunks_addr:                      u64,
	args_addr:                        u64,
	nodes_addr:                       u64,
	bounds_addr:                      u64,
	candidate_count_addr:             u64,
	chunk_count:                      u32,
	// bit0 use_frustum
	flags:                            u32,
	origin_x:                         f32,
	origin_z:                         f32,
	cell_size:                        f32,
	view_distance:                    f32,
	// Authored world rectangle (min x/z, max x/z). The cull clips each chunk's
	// AABB to it so frustum/Hi-Z culling tracks the drawn (clipped) extent and
	// chunks entirely outside the authored terrain are rejected.
	world_min_x:                      f32,
	world_min_z:                      f32,
	world_max_x:                      f32,
	world_max_z:                      f32,
}

#assert(size_of(PC_Terrain_Cull) <= 128)

// Terrain_Node is one visible tile's GPU constants. The vertex shader reads it
// by gl_InstanceIndex (the indirect command's firstInstance), derives the grid
// coordinate from gl_VertexIndex, samples the level height block and morphs toward
// the next coarser grid. Laid out as four std430 vec4s. `grid.x` is the level step
// in cells, `morph.xy` the morph band in metres and `morph.z` the height block's
// sample stride in cells.
Terrain_Node :: struct {
	gp:    [4]f32, // grid x0, grid z0, cells x, cells z
	grid:  [4]f32, // step (cells), cols, rows, lod
	morph: [4]f32, // morph band low/high (metres), height sample stride (cells), reserved
	page:  [4]f32, // block base (float index), block grid x0, block grid z0, block width
}

#assert(size_of(Terrain_Node) == 64)

// Terrain_Root is the header reached through the push constant's buffer
// reference: the clipmap height blocks, the node array buffer, the mesh transform
// constants, the micro-decal normal-depth layer and the authored world rectangle.
// The explicit `pad0` matches std430's 16-byte alignment for the trailing vec4, so
// the GLSL and Odin layouts agree. mesh.w is the clipmap block width
// (TERRAIN_CLIP_WIDTH); decal.xy is the layer's world origin, decal.z its
// resolution and decal.w the world span. `bounds` is the authored region's XZ
// extent (min x, min z, max x, max z) in world metres; the surface and depth
// fragments discard outside it so terrain stops at the authored chunk extent.
Terrain_Root :: struct {
	heights: u64, // TerrainHeightBuffer device address
	nodes:   u64, // TerrainNodeBuffer device address
	mesh:    [4]f32, // origin.x, origin.z, cell_size, clip block width
	decals:  u64, // TerrainDecalBuffer device address (0 = none)
	pad0:    u64, // std430 alignment before the trailing vec4
	decal:   [4]f32, // origin.x, origin.z, resolution, span (metres)
	bounds:  [4]f32, // authored world extent: min x, min z, max x, max z
}

#assert(size_of(Terrain_Root) == 80)

// TerrainHzbCulling.comp push constant. The candidate count is published by
// TerrainCull.comp and read from its buffer; the host dispatch is bounded by the
// chunk count.
PC_Terrain_HZB :: struct {
	frame_global_context_buffer_addr: u64,
	source_args_addr:                 u64,
	bounds_addr:                      u64,
	dest_args_addr:                   u64,
	draw_count_addr:                  u64,
	candidate_count_addr:             u64,
}

#assert(size_of(PC_Terrain_HZB) == 48)

// Terrain_Clip_State is the CPU-side clipmap for the active terrain: one height
// block per level and one cull chunk per tile, rebuilt when the camera's cell or
// the authored heights change. `blocks` and `indices` are uploaded to the frame
// slot's GPU buffers by terrain_mesh_upload_slot.
Terrain_Clip_State :: struct {
	valid:            bool,
	center_cell:      [2]i32,
	build_revision:   u64,
	build_generation: u64,
	build_view_distance: f32,
	blocks:           []f32,
	chunks:           []Terrain_Cull_Chunk,
	chunk_count:      u32,
	// level_count is the number of levels actually built (chunk_count tiles span
	// them); the height block upload needs the level count, not the tile count.
	level_count:      u32,
	indices:          []u32,
	index_count:      u32,
}

@(private)
Terrain_Mesh_State :: struct {
	lock:            sync.Mutex,
	revision:        u64,
	cells:           u32,
	height_width:    u32,
	cell_size:       f32,
	origin:          [3]f32,
	allocator:       mem.Allocator,
	// heights is the authored whole-world source; the clipmap samples it by
	// world cell. The editor owns the document, so this is the streaming source.
	heights:         []f32,
	// clip_generation is a process-monotonic build counter. terrain_mesh_set and
	// clear reset `clip` but not this, so the GPU slot's uploaded-generation gate
	// can never coincide with a fresh clipmap built from a reallocated buffer.
	clip_generation: u64,
	clip:            Terrain_Clip_State,
}

@(private)
TERRAIN_MESHES: [TERRAIN_MAX_INSTANCES]Terrain_Mesh_State

@(private)
terrain_mesh_state_at :: proc(index: int) -> ^Terrain_Mesh_State {
	if index < 0 || index >= TERRAIN_MAX_INSTANCES do return nil
	return &TERRAIN_MESHES[index]
}

// terrain_instance_offset is the byte offset of instance `index` into a fixed-
// stride buffer whose per-instance stride is `stride`.
@(private)
terrain_instance_offset :: #force_inline proc(stride: vk.DeviceSize, index: int) -> vk.DeviceSize {
	return stride * vk.DeviceSize(index)
}

// Set per frame by the upload step. True only when the previous-frame Hi-Z
// pyramid may cull terrain chunks: occlusion on, camera unchanged this frame,
// the active camera is the one the pyramid was built from, and the pyramid is
// initialized. False leaves the plain indirect draw path untouched.
@(private)
TERRAIN_HZB_ALLOWED: bool

@(private)
TERRAIN_HZB_ENV_READ: bool
@(private)
TERRAIN_HZB_ENV: bool

// terrain_hzb_env_enabled defaults to on; BF_GPU_TERRAIN_HZB=0 turns the
// terrain-as-occludee path off for A/B measurement.
@(private)
terrain_hzb_env_enabled :: proc() -> bool {
	if !TERRAIN_HZB_ENV_READ {
		TERRAIN_HZB_ENV_READ = true
		TERRAIN_HZB_ENV = os.get_env_alloc("BF_GPU_TERRAIN_HZB", context.temp_allocator) != "0"
	}
	return TERRAIN_HZB_ENV
}

// The Hi-Z pyramid each frame slot reads is MAX_FRAMES_IN_FLIGHT frames old (one
// slot per in-flight frame), and the cull projects with the current camera. That
// is only sound once the camera has been static long enough that every slot's
// pyramid was built from the current viewpoint; otherwise strafing/turning culls
// visible chunks. Track consecutive static frames and enable terrain culling
// only once the counter covers the slot ring.
@(private)
TERRAIN_HZB_CAMERA: Gpu_Camera
@(private)
TERRAIN_HZB_CAMERA_VALID: bool
@(private)
TERRAIN_HZB_SETTLED: u32

@(private)
terrain_camera_equal :: proc(a, b: ^Gpu_Camera) -> bool {
	EPS :: f32(1e-4)
	for i in 0 ..< 16 {
		if abs(a.view[i] - b.view[i]) > EPS do return false
		if abs(a.proj_vulkan[i] - b.proj_vulkan[i]) > EPS do return false
	}
	for i in 0 ..< 4 {
		if abs(a.eye[i] - b.eye[i]) > EPS do return false
		if abs(a.params[i] - b.params[i]) > EPS do return false
	}
	return true
}

// terrain_hzb_track_camera advances the consecutive-static-frame counter for the
// camera the terrain is drawn with and returns it.
terrain_hzb_track_camera :: proc(camera: ^Gpu_Camera) -> u32 {
	if camera == nil {
		TERRAIN_HZB_CAMERA_VALID = false
		TERRAIN_HZB_SETTLED = 0
		return 0
	}
	if TERRAIN_HZB_CAMERA_VALID && terrain_camera_equal(camera, &TERRAIN_HZB_CAMERA) {
		if TERRAIN_HZB_SETTLED < 1_000_000 do TERRAIN_HZB_SETTLED += 1
	} else {
		TERRAIN_HZB_SETTLED = 0
	}
	TERRAIN_HZB_CAMERA = camera^
	TERRAIN_HZB_CAMERA_VALID = true
	return TERRAIN_HZB_SETTLED
}

// terrain_mesh_set_at copies one authored height field into renderer instance
// `index`. The clipmap samples it by world cell each frame; topology is generated
// by the renderer, so the authoring-side index and chunk lists are not consumed.
// Instance 0 is the active region and owns the shared micro-decal layer.
terrain_mesh_set_at :: proc(index: int, desc: ^Core.Terrain_Mesh_Desc) -> bool {
	state := terrain_mesh_state_at(index)
	if state == nil || desc == nil do return false
	if !(desc.cell_size > 0) {
		log.warn("[BF_GPU] terrain rejected: non-positive cell size")
		return false
	}
	height_samples := int(desc.height_width) * int(desc.height_width)
	if height_samples <= 0 || desc.heights == nil do return false

	allocator := state.allocator
	if allocator.procedure == nil do allocator = context.allocator
	heights := make([]f32, height_samples, allocator)
	copy(heights, desc.heights[:height_samples])
	indices, index_count := terrain_clip_build_indices(allocator)
	if indices == nil {
		delete(heights, allocator)
		return false
	}
	blocks := make([]f32, TERRAIN_CLIP_SAMPLES * TERRAIN_CLIP_LEVELS, allocator)
	chunks := make([]Terrain_Cull_Chunk, TERRAIN_CHUNK_CAP, allocator)

	sync.mutex_lock(&state.lock)
	delete(state.heights, state.allocator)
	delete(state.clip.indices, state.allocator)
	delete(state.clip.blocks, state.allocator)
	delete(state.clip.chunks, state.allocator)
	state.allocator = allocator
	state.heights = heights
	state.cells = desc.height_width - 1
	state.height_width = desc.height_width
	state.cell_size = desc.cell_size
	state.origin = desc.origin
	state.clip = Terrain_Clip_State {
		blocks         = blocks,
		chunks         = chunks,
		indices        = indices,
		index_count    = index_count,
		build_revision = ~u64(0),
	}
	state.revision += 1
	cells := state.cells
	sync.mutex_unlock(&state.lock)

	if index == 0 && cells > 0 {
		span := f32(cells) * desc.cell_size
		res := u32(clamp(int(cells) * 2, int(TERRAIN_DECAL_MIN_RES), int(TERRAIN_DECAL_MAX_RES)))
		_ = terrain_decals_configure(desc.origin.x, desc.origin.z, span, res)
	}
	return true
}

// terrain_mesh_set publishes instance 0 (the active region).
terrain_mesh_set :: proc(desc: ^Core.Terrain_Mesh_Desc) -> bool {
	return terrain_mesh_set_at(0, desc)
}

// terrain_mesh_edited reports a revision the render thread has not consumed. It
// is called at frame setup, before culling, so a sculpt edit cannot use the
// previous frame's terrain depth as an occluder. Tracked per instance.
@(private)
TERRAIN_EDITED_REVISIONS: [TERRAIN_MAX_INSTANCES]u64

terrain_mesh_edited :: proc() -> bool {
	changed := false
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		sync.mutex_lock(&TERRAIN_MESHES[i].lock)
		revision := TERRAIN_MESHES[i].revision
		sync.mutex_unlock(&TERRAIN_MESHES[i].lock)
		if revision != TERRAIN_EDITED_REVISIONS[i] {
			TERRAIN_EDITED_REVISIONS[i] = revision
			changed = true
		}
	}
	return changed
}

terrain_mesh_clear_at :: proc(index: int) {
	state := terrain_mesh_state_at(index)
	if state == nil do return
	sync.mutex_lock(&state.lock)
	delete(state.heights, state.allocator)
	delete(state.clip.indices, state.allocator)
	delete(state.clip.blocks, state.allocator)
	delete(state.clip.chunks, state.allocator)
	state.heights = nil
	state.clip = {}
	state.cells = 0
	state.height_width = 0
	state.allocator = {}
	state.revision += 1
	sync.mutex_unlock(&state.lock)
	if index == 0 do terrain_decals_clear()
}

terrain_mesh_clear :: proc() {
	for i in 0 ..< TERRAIN_MAX_INSTANCES do terrain_mesh_clear_at(i)
}

@(private)
terrain_mesh_active_at :: proc(index: int) -> bool {
	state := terrain_mesh_state_at(index)
	if state == nil do return false
	sync.mutex_lock(&state.lock)
	active := state.cells > 0 && len(state.heights) > 0
	sync.mutex_unlock(&state.lock)
	return active
}

@(private)
terrain_mesh_active :: proc() -> bool {
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		if terrain_mesh_active_at(i) do return true
	}
	return false
}


// terrain_clip_build_indices builds the one shared tile topology: a
// TERRAIN_CLIP_TILE_QUADS^2 quad grid. Every tile of every level indexes the
// same 17x17 vertex layout, so the cull can emit an independent indirect command
// and tight AABB per tile while the index buffer stays tiny.
@(private)
terrain_clip_build_indices :: proc(allocator: mem.Allocator) -> (indices: []u32, index_count: u32) {
	q := int(TERRAIN_CLIP_TILE_QUADS)
	cols := q + 1
	indices = make([]u32, int(TERRAIN_INDEX_CAP), allocator)
	n := 0
	emit := proc(indices: []u32, n: ^int, cols, i, j: int) {
		v00 := u32(j * cols + i)
		v10 := v00 + 1
		v01 := v00 + u32(cols)
		v11 := v01 + 1
		indices[n^] = v00; n^ += 1
		indices[n^] = v10; n^ += 1
		indices[n^] = v11; n^ += 1
		indices[n^] = v00; n^ += 1
		indices[n^] = v11; n^ += 1
		indices[n^] = v01; n^ += 1
	}
	for j in 0 ..< q {
		for i in 0 ..< q do emit(indices, &n, cols, i, j)
	}
	return indices[:n], u32(n)
}

// terrain_clip_height_cell samples the authored height field at a world cell,
// clamping outside the grid so the clipmap's outer levels extend the edge
// height instead of exposing a hole.
@(private)
terrain_clip_height_cell :: proc(heights: []f32, cells, cx, cz: int) -> f32 {
	x := clamp(cx, 0, cells)
	z := clamp(cz, 0, cells)
	return heights[z * (cells + 1) + x]
}

// terrain_clip_update_at rebuilds instance `index`'s camera-centred clipmap
// blocks and per-tile chunks when the camera crosses a cell, the authored heights
// changed, or the view distance changed.
@(private)
terrain_clip_update_at :: proc(index: int, eye_x, eye_z, view_distance: f32) {
	state := terrain_mesh_state_at(index)
	if state == nil do return
	sync.mutex_lock(&state.lock)
	defer sync.mutex_unlock(&state.lock)

	cells := int(state.cells)
	cell := state.cell_size
	if cells <= 0 || !(cell > 0) || len(state.heights) == 0 || len(state.clip.blocks) == 0 {
		return
	}

	origin := state.origin
	revision := state.revision
	// Snap the clipmap centre to a coarse world quantum instead of every finest
	// cell. For the near levels (steps dividing the quantum) this leaves the
	// sampled vertex lattice invariant, so a moving camera does not resample or
	// shimmer the terrain.
	snap := f32(TERRAIN_CLIP_SNAP)
	raw_x := (eye_x - origin.x) / cell
	raw_z := (eye_z - origin.z) / cell
	cx := clamp(int(math.floor(raw_x / snap + 0.5)) * int(TERRAIN_CLIP_SNAP), 0, cells)
	cz := clamp(int(math.floor(raw_z / snap + 0.5)) * int(TERRAIN_CLIP_SNAP), 0, cells)

	clip := &state.clip
	if clip.valid && clip.center_cell.x == i32(cx) && clip.center_cell.y == i32(cz) &&
	   clip.build_revision == revision && clip.build_view_distance == view_distance {
		return
	}

	clip.center_cell = {i32(cx), i32(cz)}
	clip.build_revision = revision
	clip.build_view_distance = view_distance
	state.clip_generation += 1
	clip.build_generation = state.clip_generation
	clip.chunk_count = 0
	clip.level_count = 0

	g := int(TERRAIN_CLIP_GRID)
	tiles := int(TERRAIN_CLIP_TILES)
	tile_quads := int(TERRAIN_CLIP_TILE_QUADS)
	width := int(TERRAIN_CLIP_WIDTH)
	apron := int(TERRAIN_CLIP_APRON)
	// The central hole of a ring level is exactly the central tile block, so the
	// tiles with a coordinate in [hole_lo, hole_hi) on both axes are omitted.
	hole_lo := tiles / 4
	hole_hi := tiles - tiles / 4
	last_level_start := -1
	for l in 0 ..< int(TERRAIN_CLIP_LEVELS) {
		step := 1 << uint(l)
		half_cells := f32(g / 2 * step)
		ring_cells := f32(g / 4 * step)
		ring_m := ring_cells * cell
		// Level 0 is a full square, so it always covers the near field. A coarser
		// level only contributes the annulus [ring_m, half_cells*cell]; drop it (and
		// every coarser level, whose annulus starts even farther out) once that
		// annulus begins beyond the view distance.
		if view_distance > 0 && l > 0 && ring_m >= view_distance do break

		half := g / 2 * step
		ox := cx - half
		oz := cz - half
		block_x0 := ox - apron * step
		block_z0 := oz - apron * step
		block_base := l * int(TERRAIN_CLIP_SAMPLES)
		block := clip.blocks[block_base:block_base + int(TERRAIN_CLIP_SAMPLES)]

		for lz in 0 ..< width {
			wz := block_z0 + lz * step
			row := lz * width
			for lx in 0 ..< width {
				wx := block_x0 + lx * step
				block[row + lx] = terrain_clip_height_cell(state.heights, cells, wx, wz)
			}
		}

		// The camera can be up to TERRAIN_CLIP_MORPH_PAD cells off the clipmap
		// centre. Narrow each band by that pad so a level's outer boundary is
		// always fully morphed (k=1) and the next level's inner boundary is never
		// morphed (k=0), regardless of where the eye sits inside the cell quantum.
		// The distance itself is still measured from the live eye by the vertex
		// shader, so the morph does not step when the clipmap recentres.
		pad := f32(TERRAIN_CLIP_MORPH_PAD)
		band_hi := (half_cells - pad) * cell
		band_lo := (ring_cells + (l > 0 ? pad : 0.0)) * cell
		last_level_start = int(clip.chunk_count)

		for tz in 0 ..< tiles {
			for tx in 0 ..< tiles {
				if l > 0 && tx >= hole_lo && tx < hole_hi && tz >= hole_lo && tz < hole_hi {
					continue
				}
				blx := apron + tx * tile_quads
				blz := apron + tz * tile_quads
				min_y := f32(1e30)
				max_y := f32(-1e30)
				for lz in blz ..< blz + tile_quads + 1 {
					row := lz * width
					for lx in blx ..< blx + tile_quads + 1 {
						h := block[row + lx]
						min_y = min(min_y, h)
						max_y = max(max_y, h)
					}
				}

				tile_cells := tile_quads * step
				clip.chunks[clip.chunk_count] = Terrain_Cull_Chunk {
					coord       = {i32(ox + tx * tile_cells), i32(oz + tz * tile_cells)},
					size        = {u32(tile_cells), u32(tile_cells)},
					min_y       = min_y,
					max_y       = max_y,
					first_index = 0,
					index_count = clip.index_count,
					page        = {i32(block_base), i32(block_x0), i32(block_z0), i32(width)},
					step        = u32(step),
					segments    = u32(tile_quads),
					morph_low   = band_lo,
					morph_high  = band_hi,
				}
				clip.chunk_count += 1
			}
		}
		clip.level_count += 1
	}
	// The outermost present level has no coarser neighbour to morph toward (it
	// may be the global coarsest, or the last level the view distance kept): pin
	// every one of its tiles out of range so it draws at full resolution.
	if last_level_start >= 0 {
		for i in last_level_start ..< int(clip.chunk_count) {
			last := &clip.chunks[i]
			last.morph_low = 1e30
			last.morph_high = 1e30
		}
	}
	clip.valid = clip.chunk_count > 0
}

// terrain_mesh_stats aggregates the clipmap instances as the page inspector's
// resident set: one "page" is a level's height block, one "chunk" is a cull tile.
terrain_mesh_stats :: proc(out: ^Core.Terrain_Stats) {
	if out == nil do return
	out^ = {}
	total_levels: u32
	total_chunks: u32
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		state := &TERRAIN_MESHES[i]
		sync.mutex_lock(&state.lock)
		total_levels += state.clip.level_count
		total_chunks += state.clip.chunk_count
		sync.mutex_unlock(&state.lock)
	}
	page_bytes := u64(TERRAIN_CLIP_SAMPLES) * u64(size_of(f32))
	out^ = Core.Terrain_Stats {
		resident_pages  = total_levels,
		page_cap        = u32(TERRAIN_MAX_INSTANCES * TERRAIN_CLIP_LEVELS),
		window_pages_x  = 0,
		window_pages_z  = 0,
		resident_chunks = total_chunks,
		world_chunks    = total_chunks,
		lod_count       = u32(TERRAIN_CLIP_LEVELS),
		page_bytes      = page_bytes,
		resident_bytes  = page_bytes * u64(total_levels),
	}
}

// terrain_mesh_upload_slot copies instance `index`'s clipmap index template,
// height blocks and level chunks into this frame slot's fixed-stride slice when
// they changed, then publishes the instance root header the vertex shader reads.
@(private)
terrain_mesh_upload_slot_at :: proc(index, slot: int) -> (chunk_count: u32, ok: bool) {
	st := &DEBUG_STATE
	state := terrain_mesh_state_at(index)
	if state == nil || slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return 0, false
	if st.terrain_index_mapped[slot] == nil ||
	   st.terrain_height_mapped[slot] == nil ||
	   st.terrain_root_mapped[slot] == nil ||
	   st.terrain_chunk_mapped[slot] == nil {
		return 0, false
	}

	sync.mutex_lock(&state.lock)
	defer sync.mutex_unlock(&state.lock)
	clip := &state.clip
	if !clip.valid || clip.chunk_count == 0 do return 0, true

	height_offset := terrain_instance_offset(TERRAIN_HEIGHT_BYTES, index)
	chunk_offset := terrain_instance_offset(TERRAIN_CHUNK_DESC_BYTES, index)
	root_offset := terrain_instance_offset(TERRAIN_ROOT_BYTES, index)

	// The index template is identical for every instance, so it is uploaded once
	// per slot and shared.
	if st.terrain_slot_index_signature[slot] != 1 {
		dst := cast([^]u32)st.terrain_index_mapped[slot]
		n := min(len(clip.indices), int(TERRAIN_INDEX_CAP))
		for i in 0 ..< n do dst[i] = clip.indices[i]
		st.terrain_slot_index_signature[slot] = 1
		_ = vma.FlushAllocation(
			VULKAN_STATE.allocator,
			st.terrain_index_buffers[slot].allocation,
			0,
			vk.DeviceSize(u64(n) * u64(size_of(u32))),
		)
	}

	if st.terrain_slot_clip_generation[slot][index] != clip.build_generation {
		dst_heights := cast([^]f32)rawptr(uintptr(st.terrain_height_mapped[slot]) + uintptr(height_offset))
		// Only the levels the clipmap actually built are referenced by chunks, so
		// upload just their contiguous blocks instead of the full level stack.
		n := int(clip.level_count) * int(TERRAIN_CLIP_SAMPLES)
		for i in 0 ..< n do dst_heights[i] = clip.blocks[i]
		_ = vma.FlushAllocation(
			VULKAN_STATE.allocator,
			st.terrain_height_buffers[slot].allocation,
			height_offset,
			vk.DeviceSize(u64(n) * u64(size_of(f32))),
		)

		dst_chunks := cast([^]Terrain_Cull_Chunk)rawptr(uintptr(st.terrain_chunk_mapped[slot]) + uintptr(chunk_offset))
		nc := min(int(clip.chunk_count), int(TERRAIN_CHUNK_CAP))
		for i in 0 ..< nc do dst_chunks[i] = clip.chunks[i]
		_ = vma.FlushAllocation(
			VULKAN_STATE.allocator,
			st.terrain_chunk_buffers[slot].allocation,
			chunk_offset,
			vk.DeviceSize(u64(nc) * u64(size_of(Terrain_Cull_Chunk))),
		)
		st.terrain_slot_clip_generation[slot][index] = clip.build_generation
	}

	root := cast(^Terrain_Root)rawptr(uintptr(st.terrain_root_mapped[slot]) + uintptr(root_offset))
	root.heights = u64(st.terrain_height_buffers[slot].device_address) + u64(height_offset)
	root.nodes = u64(st.terrain_node_buffers[slot].device_address) +
		u64(terrain_instance_offset(TERRAIN_NODE_BYTES, index))
	root.mesh = {state.origin.x, state.origin.z, state.cell_size, f32(TERRAIN_CLIP_WIDTH)}
	span := f32(state.cells) * state.cell_size
	root.bounds = {
		state.origin.x,
		state.origin.z,
		state.origin.x + span,
		state.origin.z + span,
	}
	// The micro-decal layer is one world-space layer for the active region.
	if index == 0 {
		terrain_decals_upload_slot(slot, root)
	} else {
		root.decals = 0
		root.decal = {0, 0, 0, 0}
	}
	_ = vma.FlushAllocation(
		VULKAN_STATE.allocator,
		st.terrain_root_buffers[slot].allocation,
		root_offset,
		TERRAIN_ROOT_BYTES,
	)
	return clip.chunk_count, true
}

// terrain_lod_from_distance and the old per-chunk distance LOD were removed with
// the paged renderer: the clipmap derives each level's step from its index and
// drops whole coarse levels by view distance in terrain_clip_update.

// Terrain_Runtime_Config is the per-frame terrain draw policy derived from
// GPU_Runtime_Settings so a menu change applies live. The clipmap uses only the
// quality off-switch and the view distance.
Terrain_Runtime_Config :: struct {
	hidden:        bool, // terrain_quality == .Off
	view_distance: f32,  // metres; <= 0 disables the distance cull
}

// Node lookup uses the indirect command's firstInstance (gl_InstanceIndex), so
// non-zero firstInstance must be supported by indirect draws. Almost all
// hardware has it; warn once and skip terrain if not.
@(private)
TERRAIN_FIRST_INSTANCE_WARNED: bool

// terrain_runtime_config snapshots the current runtime terrain policy. Only the
// quality off-switch and view distance drive the clipmap.
terrain_runtime_config :: proc(settings: ^GPU_Runtime_Settings) -> Terrain_Runtime_Config {
	if settings == nil do return {}
	return Terrain_Runtime_Config {
		hidden        = settings.terrain_quality == u8(Core.Terrain_Quality.Off),
		view_distance = settings.terrain_view_distance,
	}
}

// terrain_mesh_bind_pipeline selects the prototype / wireframe / generated
// surface pipeline. Returns the runtime layout, or false when no surface
// pipeline is available.
@(private)
terrain_mesh_bind_pipeline :: proc(cmd: vk.CommandBuffer, slot: int, debug_code: u32) -> (layout: vk.PipelineLayout, ok: bool) {
	st := &DEBUG_STATE
	use_wireframe := debug_code == 1 && st.terrain_wireframe_pipeline != nil
	use_generated := !use_wireframe && st.terrain_generated && st.terrain_generated_pipeline != nil
	active := st.terrain_pipeline
	if use_wireframe {
		active = st.terrain_wireframe_pipeline
	} else if use_generated {
		active = st.terrain_generated_pipeline
	}
	if active == nil do return {}, false

	pipeline, pipeline_layout := vulkan_pipeline_vk(active)
	if pipeline == {} || pipeline_layout == {} do return {}, false
	vk.CmdBindPipeline(cmd, .GRAPHICS, pipeline)
	if use_generated {
		vulkan_descriptor_bind_sets(cmd, .GRAPHICS, pipeline_layout, 0, 3, slot)
	}
	return pipeline_layout, true
}

// terrain_mesh_prepare_frame builds every active instance's camera-centred
// clipmap, uploads the changed blocks/chunks to each frame-slot slice and
// publishes the per-instance level counts. The cull itself runs on the GPU in the
// culling pass (terrain_mesh_record_gpu_cull).
terrain_mesh_prepare_frame :: proc() {
	st := &DEBUG_STATE
	slot := int(VULKAN_STATE.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		st.terrain_slot_draw_count[slot][i] = 0
		st.terrain_slot_chunk_count[slot][i] = 0
		st.terrain_slot_hzb_compacted[slot][i] = false
		st.terrain_slot_prepass_compacted[slot][i] = false
		st.terrain_slot_upload_ok[slot][i] = false
		st.terrain_slot_cull_built[slot][i] = false
	}
	if !terrain_mesh_active() do return
	if st.terrain_root_mapped[slot] == nil do return

	gpu := &MODULE_STATE_VALUE.gpu
	cfg := terrain_runtime_config(&gpu.settings)
	if cfg.hidden do return
	if !VULKAN_STATE.draw_indirect_first_instance_available {
		if !TERRAIN_FIRST_INSTANCE_WARNED {
			TERRAIN_FIRST_INSTANCE_WARNED = true
			log.warn("[BF_GPU] terrain: drawIndirectFirstInstance unsupported; terrain hidden")
		}
		return
	}

	eye_x, eye_z: f32
	has_eye := false
	if cam_index := int(gpu.frame_active_camera); cam_index >= 0 && cam_index < len(gpu.cameras.data) {
		eye_x = gpu.cameras.data[cam_index].eye.x
		eye_z = gpu.cameras.data[cam_index].eye.z
		has_eye = true
	}

	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		state := &TERRAIN_MESHES[i]
		sync.mutex_lock(&state.lock)
		active := state.cells > 0 && len(state.heights) > 0
		origin := state.origin
		span := f32(state.cells) * state.cell_size * 0.5
		sync.mutex_unlock(&state.lock)
		if !active do continue

		ix, iz := eye_x, eye_z
		if !has_eye {
			// No active camera yet: centre on the instance so the first frame is valid.
			ix = origin.x + span
			iz = origin.z + span
		}
		terrain_clip_update_at(i, ix, iz, cfg.view_distance)
		nchunks, upload_ok := terrain_mesh_upload_slot_at(i, slot)
		if !upload_ok do continue
		st.terrain_slot_upload_ok[slot][i] = true
		st.terrain_slot_draw_count[slot][i] = nchunks
		st.terrain_slot_chunk_count[slot][i] = nchunks
	}
}

// terrain_mesh_record_gpu_cull runs TerrainCull.comp once per active instance:
// frustum and view-distance cull, then emit a node, indirect command and AABB per
// surviving level. It resolves the camera from ctx.cullCameraEntity so the
// CullingBounds freeze pins terrain like the other geometry.
@(private)
terrain_mesh_record_gpu_cull :: proc(
	cmd: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	gpu: ^GPU_Scene,
	_: bool,
) -> bool {
	if cmd == {} || frame == nil || gpu == nil do return false
	if !terrain_mesh_active() do return false
	st := &DEBUG_STATE
	slot := int(VULKAN_STATE.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false

	any_uploaded := false
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		if st.terrain_slot_upload_ok[slot][i] do any_uploaded = true
	}
	if !any_uploaded do return false

	cfg := terrain_runtime_config(&gpu.settings)
	if cfg.hidden {
		for i in 0 ..< TERRAIN_MAX_INSTANCES do st.terrain_slot_cull_built[slot][i] = true
		return true
	}
	if st.terrain_chunk_buffers[slot].buffer == {} ||
	   st.terrain_args_buffers[slot].buffer == {} ||
	   st.terrain_node_buffers[slot].buffer == {} ||
	   st.terrain_bounds_buffers[slot].buffer == {} ||
	   st.terrain_candidate_count_buffers[slot].buffer == {} {
		return false
	}

	flags: u32
	if gpu.settings.frustum_culling do flags |= 4

	frame_ctx := frame.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr
	chunk_base := u64(st.terrain_chunk_buffers[slot].device_address)
	args_base := u64(st.terrain_args_buffers[slot].device_address)
	node_base := u64(st.terrain_node_buffers[slot].device_address)
	bounds_base := u64(st.terrain_bounds_buffers[slot].device_address)
	candidate_base := u64(st.terrain_candidate_count_buffers[slot].device_address)

	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		if !st.terrain_slot_upload_ok[slot][i] do continue
		chunk_count := st.terrain_slot_chunk_count[slot][i]
		if chunk_count == 0 {
			st.terrain_slot_cull_built[slot][i] = true
			continue
		}

		state := &TERRAIN_MESHES[i]
		sync.mutex_lock(&state.lock)
		origin := state.origin
		cell := state.cell_size
		span := f32(state.cells) * state.cell_size
		sync.mutex_unlock(&state.lock)

		count_offset := terrain_instance_offset(vk.DeviceSize(size_of(u32)), i)
		pc := PC_Terrain_Cull {
			frame_global_context_buffer_addr = frame_ctx,
			chunks_addr                      = chunk_base + u64(terrain_instance_offset(TERRAIN_CHUNK_DESC_BYTES, i)),
			args_addr                        = args_base + u64(terrain_instance_offset(TERRAIN_ARGS_BYTES, i)),
			nodes_addr                       = node_base + u64(terrain_instance_offset(TERRAIN_NODE_BYTES, i)),
			bounds_addr                      = bounds_base + u64(terrain_instance_offset(TERRAIN_BOUNDS_BYTES, i)),
			candidate_count_addr             = candidate_base + u64(count_offset),
			chunk_count                      = chunk_count,
			flags                            = flags,
			origin_x                         = origin.x,
			origin_z                         = origin.z,
			cell_size                        = cell,
			view_distance                    = cfg.view_distance,
			world_min_x                      = origin.x,
			world_min_z                      = origin.z,
			world_max_x                      = origin.x + span,
			world_max_z                      = origin.z + span,
		}
		if !vulkan_culling_dispatch_terrain_cull(cmd, &pc, slot, 1) do return false
		vulkan_culling_barrier_compute_to_compute(cmd)
		st.terrain_slot_cull_built[slot][i] = true
	}
	return true
}

// terrain_mesh_compact_against_hzb compacts instance `index`'s candidate args
// against the bound Hi-Z pyramid into `dest_args`, bumping `dest_count`. The
// prepass and shade passes use separate destination buffers so the temporal
// prepass list never clobbers the shade pass's fresh list.
@(private)
terrain_mesh_compact_against_hzb :: proc(
	cmd: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	index: int,
	dest_args: Vulkan_Buffer,
	dest_count: Vulkan_Buffer,
) -> bool {
	if cmd == {} || frame == nil do return false
	st := &DEBUG_STATE
	slot := int(VULKAN_STATE.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false

	count := st.terrain_slot_draw_count[slot][index]
	if st.terrain_args_buffers[slot].buffer == {} ||
	   st.terrain_bounds_buffers[slot].buffer == {} ||
	   dest_args.buffer == {} ||
	   dest_count.buffer == {} ||
	   st.terrain_candidate_count_buffers[slot].buffer == {} {
		return false
	}
	if count == 0 do return true

	// The candidates were built earlier this frame; make them visible here.
	vulkan_culling_barrier_compute_to_compute(cmd)

	args_offset := terrain_instance_offset(TERRAIN_ARGS_BYTES, index)
	count_offset := terrain_instance_offset(vk.DeviceSize(size_of(u32)), index)

	// Reset the draw count as a transfer op so no thread races the reset.
	vk.CmdFillBuffer(cmd, dest_count.buffer, count_offset, 4, 0)
	indirect_count_barrier(cmd, {.TRANSFER}, {.TRANSFER_WRITE}, {.COMPUTE_SHADER}, {.SHADER_READ, .SHADER_WRITE})

	pc := PC_Terrain_HZB {
		frame_global_context_buffer_addr = frame.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		source_args_addr                 = u64(st.terrain_args_buffers[slot].device_address) + u64(args_offset),
		bounds_addr                      = u64(st.terrain_bounds_buffers[slot].device_address) + u64(terrain_instance_offset(TERRAIN_BOUNDS_BYTES, index)),
		dest_args_addr                   = u64(dest_args.device_address) + u64(args_offset),
		draw_count_addr                  = u64(dest_count.device_address) + u64(count_offset),
		candidate_count_addr             = u64(st.terrain_candidate_count_buffers[slot].device_address) + u64(count_offset),
	}
	workgroup := vulkan_compute_workgroup(CULLING_WORKGROUP_SIZE)
	groups := (count + workgroup - 1) / workgroup
	if !vulkan_culling_dispatch_terrain_hzb(cmd, &pc, slot, groups) {
		return false
	}

	// Publish the compacted args and count to the indirect draw.
	indirect_count_barrier(cmd, {.COMPUTE_SHADER}, {.SHADER_WRITE}, {.DRAW_INDIRECT}, {.INDIRECT_COMMAND_READ})
	return true
}

// terrain_mesh_record_hzb_cull compacts each active instance's GPU-built terrain
// candidates against the freshly built Hi-Z pyramid for the shading draw. Runs
// inside the shade culling compute chain before the traditional pass; on success
// the draw uses vkCmdDrawIndexedIndirectCount.
@(private)
terrain_mesh_record_hzb_cull :: proc(cmd: vk.CommandBuffer, frame: ^Frame_Context_State) -> bool {
	if cmd == {} || frame == nil do return false
	// While the CullingBounds snapshot is frozen the terrain is frustum-only
	// against the frozen cull camera; the live Hi-Z would re-cull against the
	// moving camera and undo the freeze, so draw the candidates directly.
	if renderer_get_culling_debug_frozen() do return false
	if !TERRAIN_HZB_ALLOWED do return false
	if !terrain_mesh_active() do return false
	st := &DEBUG_STATE
	slot := int(VULKAN_STATE.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false

	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		if !st.terrain_slot_upload_ok[slot][i] do continue
		if st.terrain_slot_hzb_compacted[slot][i] do continue
		if !terrain_mesh_compact_against_hzb(
			cmd, frame, i,
			st.terrain_compact_args_buffers[slot],
			st.terrain_count_buffers[slot],
		) {
			return false
		}
		st.terrain_slot_hzb_compacted[slot][i] = true
	}
	return true
}

// terrain_mesh_record_prepass_hzb_cull is the temporal (N-1) counterpart: it
// compacts each instance's candidates against the resident previous-frame pyramid
// for the depth prepass only. The shade pass later recompacts against this
// frame's fresh pyramid, so the two lists stay independent.
@(private)
terrain_mesh_record_prepass_hzb_cull :: proc(cmd: vk.CommandBuffer, frame: ^Frame_Context_State) -> bool {
	if cmd == {} || frame == nil do return false
	if renderer_get_culling_debug_frozen() do return false
	if !TERRAIN_HZB_ALLOWED do return false
	if !terrain_mesh_active() do return false
	st := &DEBUG_STATE
	slot := int(VULKAN_STATE.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false

	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		if !st.terrain_slot_upload_ok[slot][i] do continue
		if st.terrain_slot_prepass_compacted[slot][i] do continue
		if !terrain_mesh_compact_against_hzb(
			cmd, frame, i,
			st.terrain_prepass_compact_args_buffers[slot],
			st.terrain_prepass_count_buffers[slot],
		) {
			return false
		}
		st.terrain_slot_prepass_compacted[slot][i] = true
	}
	return true
}

// terrain_prepass_compact_ready reports whether the prepass draw should use the
// temporally compacted args instead of the raw candidate list.
terrain_prepass_compact_ready :: proc(compacted: bool, args_ready, count_ready: bool) -> bool {
	return compacted && args_ready && count_ready
}

// Terrain_Draw_Source resolves which args/count list an instance draws from this
// frame (the Hi-Z compacted list when the compaction ran, otherwise the raw
// candidate list), plus the fixed-stride offsets into those buffers.
@(private)
Terrain_Draw_Source :: struct {
	args_buffer:  vk.Buffer,
	args_offset:  vk.DeviceSize,
	count_buffer: vk.Buffer,
	count_offset: vk.DeviceSize,
	count:        u32,
}

@(private)
terrain_draw_source :: proc(
	slot, index: int,
	compacted: bool,
	compact_args: Vulkan_Buffer,
	compact_count: Vulkan_Buffer,
) -> (src: Terrain_Draw_Source, ok: bool) {
	st := &DEBUG_STATE
	count := st.terrain_slot_draw_count[slot][index]
	if count == 0 do return {}, false
	use_compact := compacted && compact_args.buffer != {} && compact_count.buffer != {}
	src.args_buffer = use_compact ? compact_args.buffer : st.terrain_args_buffers[slot].buffer
	src.count_buffer = use_compact ? compact_count.buffer : st.terrain_candidate_count_buffers[slot].buffer
	if src.count_buffer == {} do return {}, false
	src.args_offset = terrain_instance_offset(TERRAIN_ARGS_BYTES, index)
	src.count_offset = terrain_instance_offset(vk.DeviceSize(size_of(u32)), index)
	src.count = count
	return src, true
}

// terrain_mesh_record_indirect draws every active instance: it binds the shared
// index buffer once and issues one DrawIndexedIndirectCount per instance, pushing
// that instance's root header. The cull built each instance's args earlier this
// frame.
@(private)
terrain_mesh_record_indirect :: proc(cmd: vk.CommandBuffer) -> bool {
	st := &DEBUG_STATE
	slot := int(VULKAN_STATE.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false
	if st.terrain_index_buffers[slot].buffer == {} || st.terrain_args_buffers[slot].buffer == {} do return false

	any_ready := false
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		if st.terrain_slot_upload_ok[slot][i] && st.terrain_slot_cull_built[slot][i] {
			any_ready = true
		}
	}
	if !any_ready do return false

	gpu := &MODULE_STATE_VALUE.gpu
	camera_index := int(gpu.frame_active_camera)
	if camera_index < 0 || camera_index >= len(gpu.cameras.data) do return false
	camera := &gpu.cameras.data[camera_index]

	debug_code := terrain_debug_code()
	layout, bound := terrain_mesh_bind_pipeline(cmd, slot, debug_code)
	if !bound do return false

	mat: Terrain_Material
	terrain_material_snapshot(&mat)
	base := PC_Terrain {
		eye_xy       = {camera.eye.x, camera.eye.y},
		view_proj    = camera.view_proj_vulkan,
		vertex_count = 0,
		eye_z        = camera.eye.z,
		debug_view   = u64(debug_code),
		material0    = {mat.base_color.x, mat.base_color.y, mat.base_color.z, mat.grid_spacing},
		material1    = {mat.grid_strength, TERRAIN_SUN.x, TERRAIN_SUN.y, TERRAIN_SUN.z},
	}
	vk.CmdBindIndexBuffer(cmd, st.terrain_index_buffers[slot].buffer, 0, .UINT32)

	root_base := u64(st.terrain_root_buffers[slot].device_address)
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		if !st.terrain_slot_upload_ok[slot][i] || !st.terrain_slot_cull_built[slot][i] do continue
		src, ok := terrain_draw_source(
			slot, i,
			st.terrain_slot_hzb_compacted[slot][i],
			st.terrain_compact_args_buffers[slot],
			st.terrain_count_buffers[slot],
		)
		if !ok do continue
		pc := base
		pc.terrain_buffer_addr = root_base + u64(terrain_instance_offset(TERRAIN_ROOT_BYTES, i))
		vk.CmdPushConstants(cmd, layout, {.VERTEX, .FRAGMENT}, 0, u32(size_of(PC_Terrain)), transmute([^]u8)&pc)
		vk.CmdDrawIndexedIndirectCount(
			cmd,
			src.args_buffer,
			src.args_offset,
			src.count_buffer,
			src.count_offset,
			src.count,
			u32(size_of(GPU_Indirect_Command)),
		)
	}
	return true
}

// terrain_mesh_record_depth_prepass draws every active instance's frustum-visible
// terrain depth into the Hi-Z prepass render scope. It uses the temporally
// compacted args when the temporal prepass cull ran, otherwise the raw candidate
// list, and the depth-only terrain pipeline, so the heightfield contributes
// occluders to this frame's pyramid without shading.
@(private)
terrain_mesh_record_depth_prepass :: proc(cmd: vk.CommandBuffer) -> bool {
	st := &DEBUG_STATE
	if cmd == {} || st.terrain_depth_pipeline == nil do return false
	slot := int(VULKAN_STATE.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false
	if st.terrain_index_buffers[slot].buffer == {} || st.terrain_args_buffers[slot].buffer == {} do return false
	if st.terrain_candidate_count_buffers[slot].buffer == {} do return false

	any_ready := false
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		if st.terrain_slot_upload_ok[slot][i] && st.terrain_slot_cull_built[slot][i] {
			any_ready = true
		}
	}
	if !any_ready do return false

	gpu := &MODULE_STATE_VALUE.gpu
	camera_index := int(gpu.frame_active_camera)
	if camera_index < 0 || camera_index >= len(gpu.cameras.data) do return false
	camera := &gpu.cameras.data[camera_index]

	pipeline, layout := vulkan_pipeline_vk(st.terrain_depth_pipeline)
	if pipeline == {} || layout == {} do return false

	vk.CmdBindPipeline(cmd, .GRAPHICS, pipeline)
	base := PC_Terrain {
		eye_xy    = {camera.eye.x, camera.eye.y},
		view_proj = camera.view_proj_vulkan,
		eye_z     = camera.eye.z,
	}
	vk.CmdBindIndexBuffer(cmd, st.terrain_index_buffers[slot].buffer, 0, .UINT32)

	root_base := u64(st.terrain_root_buffers[slot].device_address)
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		if !st.terrain_slot_upload_ok[slot][i] || !st.terrain_slot_cull_built[slot][i] do continue
		src, ok := terrain_draw_source(
			slot, i,
			st.terrain_slot_prepass_compacted[slot][i],
			st.terrain_prepass_compact_args_buffers[slot],
			st.terrain_prepass_count_buffers[slot],
		)
		if !ok do continue
		pc := base
		pc.terrain_buffer_addr = root_base + u64(terrain_instance_offset(TERRAIN_ROOT_BYTES, i))
		vk.CmdPushConstants(cmd, layout, {.VERTEX, .FRAGMENT}, 0, u32(size_of(PC_Terrain)), transmute([^]u8)&pc)
		vk.CmdDrawIndexedIndirectCount(
			cmd,
			src.args_buffer,
			src.args_offset,
			src.count_buffer,
			src.count_offset,
			src.count,
			u32(size_of(GPU_Indirect_Command)),
		)
	}
	return true
}

// terrain_mesh_record_overdraw replays every active instance's indirect commands
// into the additive overdraw target. The args were built earlier in the frame.
@(private)
terrain_mesh_record_overdraw :: proc(cmd: vk.CommandBuffer) -> bool {
	st := &DEBUG_STATE
	slot := int(VULKAN_STATE.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false
	if st.terrain_overdraw_pipeline == nil do return false
	if st.terrain_index_buffers[slot].buffer == {} || st.terrain_args_buffers[slot].buffer == {} do return false

	any_ready := false
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		if st.terrain_slot_upload_ok[slot][i] && st.terrain_slot_cull_built[slot][i] {
			any_ready = true
		}
	}
	if !any_ready do return false

	pipeline, layout := vulkan_pipeline_vk(st.terrain_overdraw_pipeline)
	if pipeline == {} || layout == {} do return false

	gpu := &MODULE_STATE_VALUE.gpu
	camera_index := int(gpu.frame_active_camera)
	if camera_index < 0 || camera_index >= len(gpu.cameras.data) do return false
	camera := &gpu.cameras.data[camera_index]

	vk.CmdBindPipeline(cmd, .GRAPHICS, pipeline)
	base := PC_Terrain {
		eye_xy       = {camera.eye.x, camera.eye.y},
		view_proj    = camera.view_proj_vulkan,
		vertex_count = 0,
		eye_z        = camera.eye.z,
	}
	vk.CmdBindIndexBuffer(cmd, st.terrain_index_buffers[slot].buffer, 0, .UINT32)

	root_base := u64(st.terrain_root_buffers[slot].device_address)
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		if !st.terrain_slot_upload_ok[slot][i] || !st.terrain_slot_cull_built[slot][i] do continue
		src, ok := terrain_draw_source(
			slot, i,
			st.terrain_slot_hzb_compacted[slot][i],
			st.terrain_compact_args_buffers[slot],
			st.terrain_count_buffers[slot],
		)
		if !ok do continue
		pc := base
		pc.terrain_buffer_addr = root_base + u64(terrain_instance_offset(TERRAIN_ROOT_BYTES, i))
		vk.CmdPushConstants(cmd, layout, {.VERTEX, .FRAGMENT}, 0, u32(size_of(PC_Terrain)), transmute([^]u8)&pc)
		vk.CmdDrawIndexedIndirectCount(
			cmd,
			src.args_buffer,
			src.args_offset,
			src.count_buffer,
			src.count_offset,
			src.count,
			u32(size_of(GPU_Indirect_Command)),
		)
	}
	return true
}
