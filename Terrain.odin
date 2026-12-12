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

// World-anchored quadtree terrain (CDLOD). The authored square is partitioned by
// a quadtree of square chunks: a level-L chunk is TERRAIN_CHUNK_QUADS quads of
// step 2^L cells, so every chunk of every level shares one index template. Chunks
// are anchored to the world grid, never to the camera, so a chunk's vertex world
// positions are bit-identical until its own LOD changes: moving the camera cannot
// make the surface swim. LOD is chosen by distance (with hysteresis) and the
// height field is sampled from a per-level camera-windowed block; only the sample
// indices move with the camera, never the positions a chunk derives from its own
// origin and step. Neighbouring chunks may differ by one (or more) LODs; the
// finer chunk's shared edge geomorphs onto the coarser grid so seams are sealed.
TERRAIN_CHUNK_QUADS  :: 32
TERRAIN_CLIP_APRON   :: 2
// Height-block window per LOD, in cells of that level. Must cover the farthest
// leaf of the level (terrain_clip_update_at bounds a level-L leaf to 2.7 * its
// side from the camera), so no leaf ever samples a clamped edge.
TERRAIN_CLIP_GRID    :: 192
TERRAIN_CLIP_WIDTH   :: TERRAIN_CLIP_GRID + 1 + 2 * TERRAIN_CLIP_APRON
TERRAIN_CLIP_SAMPLES :: TERRAIN_CLIP_WIDTH * TERRAIN_CLIP_WIDTH
// Max LOD levels (step up to 2^(LEVELS-1)); the coarsest level actually used is
// bounded by the authored world size, not this array.
TERRAIN_CLIP_LEVELS  :: 10

// Independent terrain instances (authored regions). Each owns a quadtree and a
// fixed-stride slice of every per-frame GPU buffer. Index 0 is the active region.
TERRAIN_MAX_INSTANCES :: Core.TERRAIN_MAX_INSTANCES

// Every chunk is frustum/Hi-Z culled individually, so each carries its own tight
// AABB. The cap bounds a build's chunk set; the distance-driven quadtree keeps the
// live leaf count to a few hundred at any world size.
TERRAIN_CHUNK_CAP       :: 2048
// One shared chunk topology: a TERRAIN_CHUNK_QUADS^2 quad grid reused by every
// chunk of every level (a chunk's world size scales with its step).
TERRAIN_INDEX_CAP       :: TERRAIN_CHUNK_QUADS * TERRAIN_CHUNK_QUADS * 6

// terrain_clip_max_level_for_cells is the coarsest quadtree level a world of
// `cells` needs: the smallest L with TERRAIN_CHUNK_QUADS<<L >= cells, so a single
// root chunk covers the authored square and the traversal always bounds.
@(private)
terrain_clip_max_level_for_cells :: proc(cells: int) -> (max_level: int) {
	q := int(TERRAIN_CHUNK_QUADS)
	for q << uint(max_level) < cells && max_level < int(TERRAIN_CLIP_LEVELS) - 1 {
		max_level += 1
	}
	return
}

// Quadtree LOD selection: a node subdivides when the camera is nearer than
// TERRAIN_LOD_SUBDIVIDE * its side; hysteresis biases both transitions so a
// camera hovering at a threshold cannot flip a chunk's LOD every update. The
// morph band is the width, in a chunk's own segments, of the per-edge geomorph.
TERRAIN_LOD_SUBDIVIDE  :: 0.35
TERRAIN_LOD_HYSTERESIS :: 0.25
TERRAIN_LOD_MORPH_BAND :: 4.0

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

// Terrain_Cull_Chunk is one world-anchored quadtree chunk. `coord` is its world
// cell origin, `size` its cell extent (TERRAIN_CHUNK_QUADS << level), `step` its
// sample spacing and `segments` its quads per axis (always TERRAIN_CHUNK_QUADS).
// `morph_low` is the per-edge geomorph band in segments and `hole` stores, per
// edge (min-x, min-z, max-x, max-z), the coarser neighbour's step in cells (0 =
// no morph on that edge). Both are world-anchored, so a chunk is static until its
// own LOD changes.
Terrain_Cull_Chunk :: struct {
	coord:       [2]i32,
	size:        [2]u32,
	min_y:       f32,
	max_y:       f32,
	first_index: u32, // index-buffer offset of the shared tile quad list (0)
	index_count: u32, // index count of the shared tile quad list
	page:        [4]i32, // level block base (float index), block grid x0, block grid z0, block width
	step:        u32,    // cells between level samples (1, 2, 4, ...)
	segments:    u32,    // quads per axis (TERRAIN_CHUNK_QUADS)
	morph_low:   f32,    // per-edge morph band width (segments)
	morph_high:  f32,    // unused (layout only)
	hole:        [4]f32, // per-edge coarse neighbour step (cells); 0 = no morph
	center:      [2]i32, // chunk centre (cells); unused by the shader
	_pad:        [2]f32,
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

// The GLSL std430 mirror (TerrainCull.comp) aligns the ivec4 page field and the
// trailing vec4 hole to 16 bytes; keep the Odin size at that boundary so array
// strides match.
#assert(size_of(Terrain_Cull_Chunk) == 96)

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

// Terrain_Node is one visible chunk's GPU constants. The vertex shader reads it
// by gl_InstanceIndex (the indirect command's firstInstance), derives the grid
// coordinate from gl_VertexIndex, samples the level height block and geomorphs a
// shared edge onto a coarser neighbour. `grid.x` is the chunk step in cells,
// `morph.x` the morph band in segments, `morph.z` the height block's sample
// stride (equal to the step) and `hole` the per-edge coarse neighbour step.
Terrain_Node :: struct {
	gp:    [4]f32, // chunk world origin x, z (cells), extent x, z (cells)
	grid:  [4]f32, // step (cells), cols, rows, unused
	morph: [4]f32, // morph band (segments), unused, height sample stride (cells), unused
	page:  [4]f32, // block base (float index), block grid x0, block grid z0, block width
	hole:  [4]f32, // per-edge coarse neighbour step (cells); 0 = no morph
}

#assert(size_of(Terrain_Node) == 80)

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

// Terrain_Leaf_Key identifies a quadtree leaf between rebuilds so the LOD
// selection can apply hysteresis (a node remembers whether it was a leaf).
@(private)
Terrain_Leaf_Key :: struct {
	ix:    i32,
	iz:    i32,
	level: i32,
}

// Terrain_Clip_State is the CPU-side world-anchored quadtree for the active
// terrain: one height block per level and one cull chunk per visible leaf,
// rebuilt when the camera's cell or the authored heights change. `blocks`,
// `chunks` and `indices` are uploaded to the frame slot's GPU buffers by
// terrain_mesh_upload_slot.
Terrain_Clip_State :: struct {
	valid:            bool,
	center_cell:      [2]i32, // finest-snapped camera cell (rebuild gate)
	build_revision:   u64,
	build_generation: u64,
	build_view_distance: f32,
	blocks:           []f32,
	chunks:           []Terrain_Cull_Chunk,
	chunk_count:      u32,
	// level_count is the number of height blocks built (one per LOD up to the
	// world's coarsest level); the block upload needs the level count.
	level_count:      u32,
	// Per-level camera-windowed block centre (cells) and the generation bumped when
	// that block is rebuilt. The centre only affects which sample indices a chunk
	// reads, never its world positions, so recentring cannot move the surface.
	level_center:     [TERRAIN_CLIP_LEVELS][2]i32,
	level_generation: [TERRAIN_CLIP_LEVELS]u64,
	// Previous build's leaf set, for LOD hysteresis and internal-node detection.
	leaf_keys:        []Terrain_Leaf_Key,
	leaf_key_count:   u32,
	// uniform is set when the authored world fits as a static full-resolution
	// block grid: every chunk is step 1, fixed world position, and the build does
	// not depend on the camera at all, so the surface cannot move under WASD.
	// Larger worlds fall back to the camera-distance quadtree below.
	uniform:          bool,
	uniform_samples:  u32,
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
	leaf_keys := make([]Terrain_Leaf_Key, TERRAIN_CHUNK_CAP, allocator)

	sync.mutex_lock(&state.lock)
	delete(state.heights, state.allocator)
	delete(state.clip.indices, state.allocator)
	delete(state.clip.blocks, state.allocator)
	delete(state.clip.chunks, state.allocator)
	delete(state.clip.leaf_keys, state.allocator)
	state.allocator = allocator
	state.heights = heights
	state.cells = desc.height_width - 1
	state.height_width = desc.height_width
	state.cell_size = desc.cell_size
	state.origin = desc.origin
	state.clip = Terrain_Clip_State {
		blocks         = blocks,
		chunks         = chunks,
		leaf_keys      = leaf_keys,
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
	delete(state.clip.leaf_keys, state.allocator)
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


// terrain_clip_build_indices builds the one shared chunk topology: a
// TERRAIN_CHUNK_QUADS^2 quad grid. Every chunk of every level indexes the same
// vertex layout because a chunk's world size scales with its step, so the cull
// can emit an independent command and tight AABB per leaf with one tiny index
// buffer.
@(private)
terrain_clip_build_indices :: proc(allocator: mem.Allocator) -> (indices: []u32, index_count: u32) {
	q := int(TERRAIN_CHUNK_QUADS)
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

// terrain_clip_block_fill fills one level's height block, either by sampling the
// authored field at every block cell or, when `shift_x`/`shift_z` are a recentre
// shift (whole level steps), by rolling the existing block in place and sampling
// only the newly exposed edge strips. The rolled result is byte-identical to a
// full resample: a recentre moves the block origin by a multiple of the step, so
// new[lz][lx] equals old[lz+shift_z][lx+shift_x] wherever both are in range.
@(private)
terrain_clip_block_fill :: proc(
	block: []f32,
	heights: []f32,
	cells, width, step: int,
	block_x0, block_z0: int,
	shift_x, shift_z: int,
) {
	rollable := (shift_x != 0 || shift_z != 0) &&
		shift_x > -width && shift_x < width && shift_z > -width && shift_z < width
	if !rollable {
		for lz in 0 ..< width {
			wz := block_z0 + lz * step
			row := lz * width
			for lx in 0 ..< width {
				block[row + lx] = terrain_clip_height_cell(heights, cells, block_x0 + lx * step, wz)
			}
		}
		return
	}

	zlo := shift_z >= 0 ? 0 : -shift_z
	zhi := shift_z >= 0 ? width - shift_z : width
	xlo := shift_x >= 0 ? 0 : -shift_x
	xhi := shift_x >= 0 ? width - shift_x : width

	// Shift the overlap in place: new[lz][lx] = old[lz+shift_z][lx+shift_x]. Rows
	// are walked so each source row is read before it is overwritten, and mem.copy
	// (memmove) handles the in-row overlap.
	if shift_z >= 0 {
		for lz in zlo ..< zhi {
			dst := rawptr(&block[lz * width + xlo])
			src := rawptr(&block[(lz + shift_z) * width + xlo + shift_x])
			mem.copy(dst, src, (xhi - xlo) * size_of(f32))
		}
	} else {
		for lz := zhi - 1; lz >= zlo; lz -= 1 {
			dst := rawptr(&block[lz * width + xlo])
			src := rawptr(&block[(lz + shift_z) * width + xlo + shift_x])
			mem.copy(dst, src, (xhi - xlo) * size_of(f32))
		}
	}

	// Sample the newly exposed strips from the authored field (clamped at edges).
	for lz in 0 ..< width {
		wz := block_z0 + lz * step
		row := lz * width
		if lz < zlo || lz >= zhi {
			for lx in 0 ..< width {
				block[row + lx] = terrain_clip_height_cell(heights, cells, block_x0 + lx * step, wz)
			}
		} else {
			for lx in 0 ..< xlo {
				block[row + lx] = terrain_clip_height_cell(heights, cells, block_x0 + lx * step, wz)
			}
			for lx in xhi ..< width {
				block[row + lx] = terrain_clip_height_cell(heights, cells, block_x0 + lx * step, wz)
			}
		}
	}
}

// Terrain_Clip_Build carries the state shared by the recursive quadtree walk.
@(private)
Terrain_Clip_Build :: struct {
	clip:       ^Terrain_Clip_State,
	cells:      int,
	eye_x:      f32, // camera in world cells
	eye_z:      f32,
	view_cells: f32, // view distance in cells; <= 0 disables
	q:          int,
	width:      int,
	block_base: [TERRAIN_CLIP_LEVELS]int,
	block_x0:   [TERRAIN_CLIP_LEVELS]int,
	block_z0:   [TERRAIN_CLIP_LEVELS]int,
	overflow:   bool,
}

// terrain_leaf_has reports whether the previous build left a leaf at (level,ix,iz).
@(private)
terrain_leaf_has :: proc(clip: ^Terrain_Clip_State, level, ix, iz: int) -> bool {
	for i in 0 ..< int(clip.leaf_key_count) {
		k := &clip.leaf_keys[i]
		if int(k.level) == level && int(k.ix) == ix && int(k.iz) == iz do return true
	}
	return false
}

// terrain_clip_emit_leaf appends one world-anchored chunk and its height bounds.
@(private)
terrain_clip_emit_leaf :: proc(ctx: ^Terrain_Clip_Build, level, ix, iz: int) {
	clip := ctx.clip
	if int(clip.chunk_count) >= TERRAIN_CHUNK_CAP {
		ctx.overflow = true
		return
	}
	q := ctx.q
	step := 1 << uint(level)
	sz := q * step
	ox := ix * sz
	oz := iz * sz
	base := ctx.block_base[level]
	width := ctx.width
	// Block-local sample index of the chunk's first vertex. Clamped so a leaf can
	// never read past its level block even if a coverage bound is ever exceeded.
	blx := clamp((ox - ctx.block_x0[level]) / step, 0, width - 1 - q)
	blz := clamp((oz - ctx.block_z0[level]) / step, 0, width - 1 - q)
	min_y := f32(1e30)
	max_y := f32(-1e30)
	for lz in blz ..< blz + q + 1 {
		row := lz * width
		for lx in blx ..< blx + q + 1 {
			h := clip.blocks[base + row + lx]
			min_y = min(min_y, h)
			max_y = max(max_y, h)
		}
	}
	clip.chunks[clip.chunk_count] = Terrain_Cull_Chunk {
		coord       = {i32(ox), i32(oz)},
		size        = {u32(sz), u32(sz)},
		min_y       = min_y,
		max_y       = max_y,
		first_index = 0,
		index_count = clip.index_count,
		page        = {i32(base), i32(ctx.block_x0[level]), i32(ctx.block_z0[level]), i32(width)},
		step        = u32(step),
		segments    = u32(q),
		morph_low   = TERRAIN_LOD_MORPH_BAND,
		morph_high  = 0,
		hole        = {0, 0, 0, 0}, // filled by the neighbour pass
		center      = {i32(ox + sz / 2), i32(oz + sz / 2)},
	}
	clip.chunk_count += 1
}

// terrain_clip_emit_node subdivides a quadtree node while the camera is close
// enough, otherwise emits it as a leaf. LOD hysteresis biases both transitions so
// a camera hovering at a threshold cannot flip a chunk every update.
@(private)
terrain_clip_emit_node :: proc(ctx: ^Terrain_Clip_Build, level, ix, iz: int) {
	if ctx.overflow do return
	sz := ctx.q << uint(level)
	ox := ix * sz
	oz := iz * sz
	// A node wholly outside the authored square contributes nothing.
	if ox >= ctx.cells || oz >= ctx.cells || ox + sz <= 0 || oz + sz <= 0 do return

	// Chebyshev distance from the camera to the node square, in cells.
	dx := f32(0)
	if ctx.eye_x < f32(ox) {
		dx = f32(ox) - ctx.eye_x
	} else if ctx.eye_x > f32(ox + sz) {
		dx = ctx.eye_x - f32(ox + sz)
	}
	dz := f32(0)
	if ctx.eye_z < f32(oz) {
		dz = f32(oz) - ctx.eye_z
	} else if ctx.eye_z > f32(oz + sz) {
		dz = ctx.eye_z - f32(oz + sz)
	}
	dist := max(dx, dz)
	if ctx.view_cells > 0 && dist > ctx.view_cells do return

	if level > 0 {
		thresh := f32(TERRAIN_LOD_SUBDIVIDE) * f32(sz)
		was_leaf := terrain_leaf_has(ctx.clip, level, ix, iz)
		was_internal := terrain_leaf_has(ctx.clip, level - 1, 2 * ix, 2 * iz) ||
			terrain_leaf_has(ctx.clip, level - 1, 2 * ix + 1, 2 * iz) ||
			terrain_leaf_has(ctx.clip, level - 1, 2 * ix, 2 * iz + 1) ||
			terrain_leaf_has(ctx.clip, level - 1, 2 * ix + 1, 2 * iz + 1)
		if was_leaf {
			thresh *= 1.0 - TERRAIN_LOD_HYSTERESIS
		} else if was_internal {
			thresh *= 1.0 + TERRAIN_LOD_HYSTERESIS
		}
		if dist < thresh {
			terrain_clip_emit_node(ctx, level - 1, 2 * ix, 2 * iz)
			terrain_clip_emit_node(ctx, level - 1, 2 * ix + 1, 2 * iz)
			terrain_clip_emit_node(ctx, level - 1, 2 * ix, 2 * iz + 1)
			terrain_clip_emit_node(ctx, level - 1, 2 * ix + 1, 2 * iz + 1)
			return
		}
	}
	terrain_clip_emit_leaf(ctx, level, ix, iz)
}

// terrain_clip_find_step returns the step of the leaf chunk containing (px,pz),
// or 0 when the point is outside every leaf (e.g. beyond the world edge).
@(private)
terrain_clip_find_step :: proc(chunks: []Terrain_Cull_Chunk, count: int, px, pz: f32) -> u32 {
	for i in 0 ..< count {
		c := &chunks[i]
		if px >= f32(c.coord[0]) && px < f32(c.coord[0] + i32(c.size[0])) &&
		   pz >= f32(c.coord[1]) && pz < f32(c.coord[1] + i32(c.size[1])) {
			return c.step
		}
	}
	return 0
}

// terrain_clip_update_at rebuilds instance `index`'s chunks. Small worlds that fit
// as a static full-resolution block grid are rebuilt only when the authored
// heights change (never on camera motion); larger worlds use the camera-distance
// quadtree, rebuilt when the camera crosses a cell or the view distance changes.
@(private)
terrain_clip_update_at :: proc(index: int, eye_x, eye_z, view_distance: f32) {
	state := terrain_mesh_state_at(index)
	if state == nil do return
	sync.mutex_lock(&state.lock)
	defer sync.mutex_unlock(&state.lock)

	cells := int(state.cells)
	cell := state.cell_size
	if cells <= 0 || !(cell > 0) || len(state.heights) == 0 || len(state.clip.blocks) == 0 do return

	origin := state.origin
	revision := state.revision
	clip := &state.clip
	if len(clip.chunks) == 0 || len(clip.leaf_keys) == 0 do return

	eye_cell_x := (eye_x - origin.x) / cell
	eye_cell_z := (eye_z - origin.z) / cell
	center := [2]i32 {
		i32(math.floor(f64(eye_cell_x) + 0.5)),
		i32(math.floor(f64(eye_cell_z) + 0.5)),
	}

	q := int(TERRAIN_CHUNK_QUADS)
	field_samples := (cells + 1) * (cells + 1)
	level_budget := int(TERRAIN_CLIP_SAMPLES) * int(TERRAIN_CLIP_LEVELS)
	chunks_axis := (cells + q - 1) / q
	// A world whose whole height field fits in the per-instance height buffer (and
	// whose step-1 chunk grid fits the chunk cap) is rendered as a static blocked
	// mesh: no LOD, no per-frame rebuild, so nothing can shift under WASD.
	uniform := field_samples <= level_budget &&
		chunks_axis * chunks_axis <= int(TERRAIN_CHUNK_CAP)

	if clip.valid && clip.build_revision == revision && clip.uniform == uniform {
		if uniform {
			// Static mesh: independent of camera and view distance.
			return
		}
		if clip.build_view_distance == view_distance && clip.center_cell == center do return
	}

	// Rolling a level block is only valid when the previous build was the same
	// quadtree over the same revision (its level_center still matches the block
	// layout). Any other transition full-resamples.
	structure_same := clip.valid && !clip.uniform && clip.build_revision == revision &&
		clip.build_view_distance == view_distance

	clip.build_revision = revision
	clip.build_view_distance = view_distance
	state.clip_generation += 1
	clip.build_generation = state.clip_generation
	clip.chunk_count = 0
	clip.center_cell = center
	clip.uniform = uniform

	if uniform {
		clip.uniform_samples = u32(field_samples)
		clip.level_count = 1
		clip.level_generation[0] = clip.build_generation
		clip.leaf_key_count = 0
		if len(clip.blocks) < field_samples do return
		copy(clip.blocks[:field_samples], state.heights)
		width := cells + 1
		for cz in 0 ..< chunks_axis {
			for cx in 0 ..< chunks_axis {
				ox := cx * q
				oz := cz * q
				min_y := f32(1e30)
				max_y := f32(-1e30)
				for lz in oz ..< oz + q + 1 {
					for lx in ox ..< ox + q + 1 {
						h := terrain_clip_height_cell(state.heights, cells, lx, lz)
						min_y = min(min_y, h)
						max_y = max(max_y, h)
					}
				}
				if int(clip.chunk_count) >= TERRAIN_CHUNK_CAP do break
				clip.chunks[clip.chunk_count] = Terrain_Cull_Chunk {
					coord       = {i32(ox), i32(oz)},
					size        = {u32(q), u32(q)},
					min_y       = min_y,
					max_y       = max_y,
					first_index = 0,
					index_count = clip.index_count,
					// Whole field at stride 1, sampled by absolute world cell.
					page        = {0, 0, 0, i32(width)},
					step        = 1,
					segments    = u32(q),
					morph_low   = TERRAIN_LOD_MORPH_BAND,
					morph_high  = 0,
					hole        = {0, 0, 0, 0},
					center      = {i32(ox + q / 2), i32(oz + q / 2)},
				}
				clip.chunk_count += 1
			}
		}
		clip.valid = clip.chunk_count > 0
		return
	}

	clip.uniform_samples = 0

	max_level := terrain_clip_max_level_for_cells(cells)
	level_count := max_level + 1
	width := int(TERRAIN_CLIP_WIDTH)
	apron := int(TERRAIN_CLIP_APRON)

	clip.level_count = u32(level_count)

	ctx := Terrain_Clip_Build {
		clip       = clip,
		cells      = cells,
		eye_x      = eye_cell_x,
		eye_z      = eye_cell_z,
		view_cells = view_distance > 0 ? view_distance / cell : 0,
		q          = q,
		width      = width,
	}

	// Per-level camera-windowed height blocks. Only the sample indices a chunk
	// reads move with the camera; its world positions come from its own origin and
	// step, so recentring these blocks cannot move the surface.
	for l in 0 ..< level_count {
		step := 1 << uint(l)
		half_block := int(TERRAIN_CLIP_GRID) / 2
		bx := int(math.floor(f64(eye_cell_x) / f64(step) + 0.5)) * step
		bz := int(math.floor(f64(eye_cell_z) / f64(step) + 0.5)) * step
		block_x0 := bx - half_block*step - apron*step
		block_z0 := bz - half_block*step - apron*step
		block_base := l * int(TERRAIN_CLIP_SAMPLES)
		changed := !structure_same || clip.level_center[l] != [2]i32{i32(bx), i32(bz)}
		if changed {
			shift_x, shift_z := 0, 0
			if structure_same {
				shift_x = (bx - int(clip.level_center[l].x)) / step
				shift_z = (bz - int(clip.level_center[l].y)) / step
			}
			block := clip.blocks[block_base:block_base + int(TERRAIN_CLIP_SAMPLES)]
			terrain_clip_block_fill(block, state.heights, cells, width, step, block_x0, block_z0, shift_x, shift_z)
			// Key the per-level upload generation to the monotonic build generation so
			// it never collides with a stale slot after a terrain re-publish.
			clip.level_generation[l] = clip.build_generation
		}
		clip.level_center[l] = [2]i32{i32(bx), i32(bz)}
		ctx.block_base[l] = block_base
		ctx.block_x0[l] = block_x0
		ctx.block_z0[l] = block_z0
	}

	// Traverse from a world-covering root (max_level makes one root cover `cells`).
	root := q << uint(max_level)
	root_x := (cells + root - 1) / root
	if root_x < 1 do root_x = 1
	for rz in 0 ..< root_x {
		for rx in 0 ..< root_x {
			terrain_clip_emit_node(&ctx, max_level, rx, rz)
		}
	}
	clip.valid = clip.chunk_count > 0

	// Per-edge coarse neighbour steps for the CDLOD edge morph. Leaves partition
	// the world, so a half-cell probe just outside an edge lands in the neighbour.
	for i in 0 ..< int(clip.chunk_count) {
		c := &clip.chunks[i]
		x0 := f32(c.coord[0])
		z0 := f32(c.coord[1])
		x1 := f32(c.coord[0] + i32(c.size[0]))
		z1 := f32(c.coord[1] + i32(c.size[1]))
		cx := (x0 + x1) * 0.5
		cz := (z0 + z1) * 0.5
		own := c.step
		neighbours := [4]u32 {
			terrain_clip_find_step(clip.chunks, int(clip.chunk_count), x0 - 0.5, cz),
			terrain_clip_find_step(clip.chunks, int(clip.chunk_count), cx, z0 - 0.5),
			terrain_clip_find_step(clip.chunks, int(clip.chunk_count), x1 + 0.5, cz),
			terrain_clip_find_step(clip.chunks, int(clip.chunk_count), cx, z1 + 0.5),
		}
		max_target := own * u32(q)
		for e in 0 ..< 4 {
			if neighbours[e] > own {
				c.hole[e] = f32(min(neighbours[e], max_target))
			} else {
				c.hole[e] = 0
			}
		}
	}

	// Record this build's leaf set for the next update's hysteresis.
	clip.leaf_key_count = 0
	for i in 0 ..< int(clip.chunk_count) {
		if int(clip.leaf_key_count) >= len(clip.leaf_keys) do break
		c := &clip.chunks[i]
		level := 0
		s := c.step
		for s > 1 {
			s >>= 1
			level += 1
		}
		sz := q << uint(level)
		clip.leaf_keys[clip.leaf_key_count] = Terrain_Leaf_Key {
			ix    = c.coord[0] / i32(sz),
			iz    = c.coord[1] / i32(sz),
			level = i32(level),
		}
		clip.leaf_key_count += 1
	}
}

// terrain_mesh_stats aggregates the clipmap instances as the page inspector's
// resident set: one "page" is a level's height block, one "chunk" is a cull leaf.
terrain_mesh_stats :: proc(out: ^Core.Terrain_Stats) {
	if out == nil do return
	out^ = {}
	total_levels: u32
	total_chunks: u32
	total_bytes: u64
	page_bytes := u64(TERRAIN_CLIP_SAMPLES) * u64(size_of(f32))
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		state := &TERRAIN_MESHES[i]
		sync.mutex_lock(&state.lock)
		total_levels += state.clip.level_count
		total_chunks += state.clip.chunk_count
		if state.clip.uniform {
			total_bytes += u64(state.clip.uniform_samples) * u64(size_of(f32))
		} else {
			total_bytes += page_bytes * u64(state.clip.level_count)
		}
		sync.mutex_unlock(&state.lock)
	}
	out^ = Core.Terrain_Stats {
		resident_pages  = total_levels,
		page_cap        = u32(TERRAIN_MAX_INSTANCES * TERRAIN_CLIP_LEVELS),
		window_pages_x  = 0,
		window_pages_z  = 0,
		resident_chunks = total_chunks,
		world_chunks    = total_chunks,
		lod_count       = u32(TERRAIN_CLIP_LEVELS),
		page_bytes      = page_bytes,
		resident_bytes  = total_bytes,
	}
}

// terrain_mesh_upload_slot copies instance `index`'s shared index template, height
// blocks and visible leaf chunks into this frame slot's fixed-stride slice when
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

	// Chunks change whenever the build changes (quadtree leaf set or uniform grid),
	// so they are gated on the whole-build generation. The height field is gated
	// separately: a uniform build uploads the whole field once, while the quadtree
	// uploads one camera-windowed block per level.
	if st.terrain_slot_clip_generation[slot][index] != clip.build_generation {
		dst_chunks := cast([^]Terrain_Cull_Chunk)rawptr(uintptr(st.terrain_chunk_mapped[slot]) + uintptr(chunk_offset))
		nc := min(int(clip.chunk_count), int(TERRAIN_CHUNK_CAP))
		mem.copy(rawptr(dst_chunks), rawptr(raw_data(clip.chunks)), nc * size_of(Terrain_Cull_Chunk))
		_ = vma.FlushAllocation(
			VULKAN_STATE.allocator,
			st.terrain_chunk_buffers[slot].allocation,
			chunk_offset,
			vk.DeviceSize(u64(nc) * u64(size_of(Terrain_Cull_Chunk))),
		)
		st.terrain_slot_clip_generation[slot][index] = clip.build_generation
	}

	if clip.uniform {
		// Static full-resolution field: one contiguous block at the instance's height
		// base, sampled by absolute world cell (page = {0, 0, 0, cells+1}).
		if st.terrain_slot_level_generation[slot][index][0] != clip.level_generation[0] {
			n := int(min(clip.uniform_samples, u32(len(clip.blocks))))
			bytes := vk.DeviceSize(u64(n) * u64(size_of(f32)))
			dst_heights := cast([^]f32)rawptr(uintptr(st.terrain_height_mapped[slot]) + uintptr(height_offset))
			mem.copy(rawptr(dst_heights), rawptr(raw_data(clip.blocks)), int(bytes))
			_ = vma.FlushAllocation(
				VULKAN_STATE.allocator,
				st.terrain_height_buffers[slot].allocation,
				height_offset,
				bytes,
			)
			st.terrain_slot_level_generation[slot][index][0] = clip.level_generation[0]
		}
	} else {
		block_bytes := vk.DeviceSize(u64(TERRAIN_CLIP_SAMPLES) * u64(size_of(f32)))
		for l in 0 ..< int(clip.level_count) {
			if st.terrain_slot_level_generation[slot][index][l] == clip.level_generation[l] do continue
			block_offset := height_offset + vk.DeviceSize(u64(l)) * block_bytes
			dst_heights := cast([^]f32)rawptr(uintptr(st.terrain_height_mapped[slot]) + uintptr(block_offset))
			mem.copy(rawptr(dst_heights), rawptr(&clip.blocks[l * int(TERRAIN_CLIP_SAMPLES)]), int(block_bytes))
			_ = vma.FlushAllocation(
				VULKAN_STATE.allocator,
				st.terrain_height_buffers[slot].allocation,
				block_offset,
				block_bytes,
			)
			st.terrain_slot_level_generation[slot][index][l] = clip.level_generation[l]
		}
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
