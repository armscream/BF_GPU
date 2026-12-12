// BF_GPU/Terrain.odin
//
// Indexed terrain mega mesh. The editor publishes one shared vertex/index
// buffer plus per-chunk index ranges; the renderer derives each chunk's XZ
// bounds, selects a pre-baked LOD from camera distance and writes one indirect
// command per visible chunk. Visible chunks are drawn with a single
// vkCmdDrawIndexedIndirect, or vkCmdDrawIndexedIndirectCount when the Hi-Z
// terrain-as-occludee compaction runs. Unlike the old overlay mesh path, the
// terrain is only re-uploaded when its revision changes.

package BF_GPU

import "core:log"
import "core:math"
import "core:mem"
import "core:os"
import "core:sync"
import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"
import Core "../../Core"
import mth "../../Core/BF_Math"

// Page geometry. A page is a fixed block of tiles; each resident page owns one
// height block in the GPU pool. The block carries a one-cell apron on every side
// so central-difference normals and the LOD morph sample the neighbouring page's
// real heights: page boundaries are watertight without depending on residency.
//
// A tile is a big LOD node (64 cells) so it carries seven doubling LOD levels:
// step 1,2,4,8,16,32,64. Near detail stays at one sample per cell while distant
// terrain coarsens four times further than a 16-cell tile could, and the larger
// tile cuts the chunk count per unit area, which is what lets the residency
// window grow. A page stays 128 cells, so height blocks and page seams are
// unchanged.
TERRAIN_TILE_CELLS  :: 64
TERRAIN_PAGE_TILES  :: 2
TERRAIN_PAGE_CELLS  :: TERRAIN_TILE_CELLS * TERRAIN_PAGE_TILES
TERRAIN_PAGE_APRON  :: 1
TERRAIN_PAGE_WIDTH  :: TERRAIN_PAGE_CELLS + 2 * TERRAIN_PAGE_APRON + 1
TERRAIN_PAGE_SAMPLES :: TERRAIN_PAGE_WIDTH * TERRAIN_PAGE_WIDTH

// Residency window: a 16x16 page square around the camera. A page is 128 cells,
// so the window covers 2048 cells per axis (twice the old 8x8 block). With
// 64-cell tiles the window is 32x32 tiles, which still fits the chunk budget.
// The window follows the runtime view-distance setting within this bound. Extra
// slots above the window are grace slots: a page that leaves the window survives
// a few frames so camera jitter does not re-upload it.
TERRAIN_RESIDENT_PAGE_AXIS   :: 16
TERRAIN_RESIDENT_PAGE_WINDOW :: TERRAIN_RESIDENT_PAGE_AXIS * TERRAIN_RESIDENT_PAGE_AXIS
TERRAIN_RESIDENT_PAGE_CAP    :: 288
TERRAIN_PAGE_GRACE_FRAMES    :: u64(30)

// Far tier (strictly coarse): a far page is TERRAIN_FAR_PAGE_CELLS wide and is
// sampled every TERRAIN_FAR_STEP cells, so one far block is (cells/step)^2 floats
// instead of (cells)^2. A far chunk reuses the shared 64-segment LOD index
// templates at a base step of TERRAIN_FAR_STEP, giving page-sized chunks that
// extend the drawn radius cheaply. The far pool lives after the near pool in the
// same height buffer, so Terrain.vert keeps a single buffer reference.
TERRAIN_FAR_PAGE_CELLS :: 1024
TERRAIN_FAR_STEP       :: 16
TERRAIN_FAR_SEGMENTS   :: TERRAIN_FAR_PAGE_CELLS / TERRAIN_FAR_STEP
TERRAIN_FAR_WIDTH      :: TERRAIN_FAR_SEGMENTS + 2 * TERRAIN_PAGE_APRON + 1
TERRAIN_FAR_SAMPLES    :: TERRAIN_FAR_WIDTH * TERRAIN_FAR_WIDTH
// Far window around the camera: 20x20 pages of 1024 cells = ~20k cells per axis,
// so at 1 m cells the far tier reaches ~10 km radius. A few grace slots absorb
// camera jitter.
TERRAIN_FAR_PAGE_AXIS  :: 20
TERRAIN_FAR_PAGE_CAP   :: TERRAIN_FAR_PAGE_AXIS * TERRAIN_FAR_PAGE_AXIS + 64
// Float offset of the far pool inside the combined height buffer.
TERRAIN_FAR_POOL_BASE  :: TERRAIN_PAGE_SAMPLES * TERRAIN_RESIDENT_PAGE_CAP
// Positive normalized-depth bias that tucks the coarse far tier behind the
// detailed near tier where they overlap, so the near surface always wins depth.
TERRAIN_FAR_DEPTH_BIAS :: f32(0.0005)

// One chunk per resident tile. With 64-cell tiles a 16-page window is 32x32
// tiles (1024 chunks); the template holds every LOD of one tile, including the
// coarsest step-64 quad. Far pages add one page-sized chunk each.
TERRAIN_CHUNK_CAP     :: 4_096
TERRAIN_TILE_AXIS_MAX :: 64
TERRAIN_INDEX_CAP     :: 32_768

// Per-LOD index templates. A tile is TERRAIN_TILE_CELLS cells and carries one
// regular grid per doubling step (1, 2, 4, ... 64); Terrain.vert reconstructs the
// per-LOD grid from the shared template sent with each chunk.
TERRAIN_MESH_LOD_COUNT :: 7

// Terrain_Lod_Template is the shared per-tile index layout: the index range of
// each LOD's regular grid inside the one shared index buffer.
Terrain_Lod_Template :: struct {
	first_index: [TERRAIN_MESH_LOD_COUNT]u32,
	index_count: [TERRAIN_MESH_LOD_COUNT]u32,
}

// Terrain_Chunk is the runtime-generated per-tile descriptor. The old editor
// published Core.Terrain_Mesh_Chunk; the renderer now derives these from the
// authored height field, so no authoring topology/indices cross the boundary.
Terrain_Chunk :: struct {
	coord:       [2]i32,
	size:        [2]u32,
	min_y:       f32,
	max_y:       f32,
	first_index: [TERRAIN_MESH_LOD_COUNT]u32,
	index_count: [TERRAIN_MESH_LOD_COUNT]u32,
}

#assert(TERRAIN_RESIDENT_PAGE_WINDOW * TERRAIN_PAGE_TILES * TERRAIN_PAGE_TILES <= TERRAIN_CHUNK_CAP)
#assert(TERRAIN_RESIDENT_PAGE_CAP >= TERRAIN_RESIDENT_PAGE_WINDOW)
#assert(TERRAIN_RESIDENT_PAGE_AXIS * TERRAIN_PAGE_TILES <= TERRAIN_TILE_AXIS_MAX)
#assert(TERRAIN_FAR_PAGE_CELLS == TERRAIN_FAR_STEP * TERRAIN_TILE_CELLS)
#assert(TERRAIN_RESIDENT_PAGE_WINDOW * TERRAIN_PAGE_TILES * TERRAIN_PAGE_TILES + TERRAIN_FAR_PAGE_CAP <= TERRAIN_CHUNK_CAP)

TERRAIN_INDEX_BYTES  :: vk.DeviceSize(size_of(u32) * TERRAIN_INDEX_CAP)
TERRAIN_ARGS_BYTES   :: vk.DeviceSize(size_of(GPU_Indirect_Command) * TERRAIN_CHUNK_CAP)
TERRAIN_HEIGHT_BYTES :: vk.DeviceSize(size_of(f32) * (TERRAIN_FAR_POOL_BASE + TERRAIN_FAR_SAMPLES * TERRAIN_FAR_PAGE_CAP))
TERRAIN_NODE_BYTES   :: vk.DeviceSize(size_of(Terrain_Node) * TERRAIN_CHUNK_CAP)
TERRAIN_ROOT_BYTES   :: vk.DeviceSize(size_of(Terrain_Root))

// Terrain-as-occludee. Bounds is two vec4s (min.xyz, max.xyz) so the std430
// stride matches TerrainBoundsBuffer in TerrainHzbCulling.comp.
Terrain_HZB_Bounds :: struct {
	min: [4]f32,
	max: [4]f32,
}

TERRAIN_BOUNDS_BYTES :: vk.DeviceSize(size_of(Terrain_HZB_Bounds) * TERRAIN_CHUNK_CAP)

// Terrain_Cull_Chunk is the GPU cull's per-chunk input: the authored chunk plus
// the page that owns its height block. TerrainCull.comp copies `page` into the
// node so Terrain.vert can index the resident height slot.
Terrain_Cull_Chunk :: struct {
	coord:       [2]i32,
	size:        [2]u32,
	min_y:       f32,
	max_y:       f32,
	first_index: [TERRAIN_MESH_LOD_COUNT]u32,
	index_count: [TERRAIN_MESH_LOD_COUNT]u32,
	page:        [4]i32, // absolute pool base (float index), block grid x0, block grid z0, block width
}

#assert(size_of(Terrain_Cull_Chunk) == 96)
TERRAIN_CHUNK_DESC_BYTES :: vk.DeviceSize(size_of(Terrain_Cull_Chunk) * TERRAIN_CHUNK_CAP)

// TerrainCull.comp push constant. One workgroup owns every chunk so the CDLOD
// adjacency relax can run in shared memory.
PC_Terrain_Cull :: struct {
	frame_global_context_buffer_addr: u64,
	chunks_addr:                      u64,
	args_addr:                        u64,
	nodes_addr:                       u64,
	bounds_addr:                      u64,
	candidate_count_addr:             u64,
	lod_state_addr:                   u64,
	chunk_count:                      u32, // near chunk count
	lod_count:                        u32,
	// Packed flags: bit0 use_runtime, bit1 auto_lod, bit2 use_frustum,
	// bit3 reset_state, bit4 commit_state (final pass only; the prepass + shade
	// re-run must not step LOD twice).
	flags:                            u32,
	origin_x:                         f32,
	origin_z:                         f32,
	cell_size:                        f32,
	// Packed resident grid origin (tile coords, 16 bits each) so the cull's
	// adjacency grid is local to the window instead of the whole world.
	grid_min:                         u32,
	tile_cells:                       f32,
	authored_lod:                     f32,
	lod0_distance:                    f32,
	band_unit:                        f32,
	view_distance:                    f32,
	// Far tier: far chunks are chunk_count-adjacent in the same buffer, in
	// [far_offset, far_offset + far_count). They are page-sized and skip the
	// near-tile adjacency grid. near_radius is the near window's inscribed radius
	// in metres; far chunks closer than min(view_distance, near_radius) are skipped
	// so the coarse tier only fills beyond the detailed tier.
	far_offset:                       u32,
	far_count:                        u32,
	near_radius:                      f32,
}

#assert(size_of(PC_Terrain_Cull) <= 128)

// Terrain_Node is one visible chunk's GPU constants. The vertex shader reads it
// by gl_InstanceIndex (the indirect command's firstInstance), derives the grid
// coordinate from gl_VertexIndex, samples the height field and morphs toward the
// next coarser grid. Laid out as three std430 vec4s. `grid.morph.z` carries the
// height-pool sample stride (1 near, 16 far) and `morph.w` a positive far depth
// bias.
Terrain_Node :: struct {
	gp:    [4]f32, // grid x0, grid z0, cells x, cells z
	grid:  [4]f32, // step (cells), cols, rows, lod
	morph: [4]f32, // morph band low/high (metres), reserved, reserved
	page:  [4]f32, // absolute pool base (float index), block grid x0, block grid z0, block width
}

#assert(size_of(Terrain_Node) == 64)

// Terrain_Root is the header reached through the push constant's buffer
// reference: the height page pool, the node array buffer, the mesh transform
// constants, and the micro-decal normal-depth layer. The explicit `pad0` matches
// std430's 16-byte alignment for the trailing vec4, so the GLSL and Odin layouts
// agree. mesh.w is the page block width, not the world width; decal.xy is the
// layer's world origin, decal.z its resolution and decal.w the world span.
Terrain_Root :: struct {
	heights: u64, // TerrainHeightBuffer device address
	nodes:   u64, // TerrainNodeBuffer device address
	mesh:    [4]f32, // origin.x, origin.z, cell_size, page_block_width
	decals:  u64, // TerrainDecalBuffer device address (0 = none)
	pad0:    u64, // std430 alignment before the trailing vec4
	decal:   [4]f32, // origin.x, origin.z, resolution, span (metres)
}

#assert(size_of(Terrain_Root) == 64)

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

@(private)
Terrain_Mesh_State :: struct {
	lock:            sync.Mutex,
	revision:        u64,
	index_count:     int,
	chunk_count:     int,
	cells:           u32,
	// tile_axis is the dense row-major tile grid the editor publishes: chunk
	// index == tile_z * tile_axis + tile_x.
	tile_axis:       int,
	tile_cells:      int,
	height_width:    u32,
	cell_size:       f32,
	origin:          [3]f32,
	chunk_edge:      f32,
	lod_distance:    f32,
	auto_lod:        bool,
	index_signature: u64,
	allocator:       mem.Allocator,
	// heights is the authored whole-world source (the editor owns the document,
	// so it is the streaming source); indices is the shared uniform LOD template.
	heights:         []f32,
	indices:         []u32,
	chunks:          []Terrain_Chunk,
}

@(private)
TERRAIN_MESH: Terrain_Mesh_State

// Residency: a fixed pool of page slots. Each slot holds one page's height block
// in every frame slot's height buffer, so GPU height memory is bounded by the
// pool instead of the authored world size.
@(private)
Terrain_Page_Slot :: struct {
	valid:     bool,
	px:        i32,
	pz:        i32,
	last_used: u64,
}

@(private)
TERRAIN_PAGE_SLOTS: [TERRAIN_RESIDENT_PAGE_CAP]Terrain_Page_Slot
@(private)
TERRAIN_RESIDENCY_FRAME: u64
@(private)
TERRAIN_RESIDENCY_GENERATION: u64
@(private)
TERRAIN_PAGE_LAYOUT: u64

// Per-page content hashes of the staged height blocks (index pz*axis + px), so
// the upload step re-uploads only pages whose samples changed instead of every
// resident page on each sculpt stroke.
@(private)
TERRAIN_PAGE_HASH: []u64
@(private)
TERRAIN_PAGE_HASH_AXIS: int

// Current resident window in page coordinates: [min, max). The chunk builder and
// the cull's grid origin both derive from it.
@(private)
TERRAIN_WINDOW_MIN_X: i32
@(private)
TERRAIN_WINDOW_MIN_Z: i32
@(private)
TERRAIN_WINDOW_MAX_X: i32
@(private)
TERRAIN_WINDOW_MAX_Z: i32

// Far tier residency: a fixed pool of coarse page blocks in the same height
// buffer as the near pool (base offset TERRAIN_FAR_POOL_BASE). The window follows
// the camera in far-page coords; there is no per-page grace (the far tier is
// cheap and fully re-extracted only when its hash moves).
@(private)
TERRAIN_FAR_SLOTS: [TERRAIN_FAR_PAGE_CAP]Terrain_Page_Slot
@(private)
TERRAIN_FAR_FRAME: u64
@(private)
TERRAIN_FAR_GENERATION: u64
@(private)
TERRAIN_FAR_WINDOW_MIN_X: i32
@(private)
TERRAIN_FAR_WINDOW_MIN_Z: i32
@(private)
TERRAIN_FAR_WINDOW_MAX_X: i32
@(private)
TERRAIN_FAR_WINDOW_MAX_Z: i32
@(private)
TERRAIN_FAR_PAGE_HASH: []u64
@(private)
TERRAIN_FAR_PAGE_HASH_AXIS: int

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

// terrain_hzb_gate resolves whether terrain-as-occludee culling may run this
// frame. The previous-frame (fallback) pyramid is safe under async compute: it is
// written at end of frame on the graphics queue, every image uses concurrent
// sharing, and the submission that wrote it completes before this frame's leading
// compute cull. The depth-prepass path keeps async-off until its mid-frame pyramid
// visibility across queues is proven.
terrain_hzb_gate :: proc(
	occlusion_enabled, camera_valid, env_enabled, terrain_active: bool,
	pyramid_fresh: bool,
	settled: u32,
	cpu_visibility, async_active, hiz_initialized, camera_present: bool,
) -> bool {
	if !occlusion_enabled || !camera_valid || !env_enabled || !terrain_active do return false
	if !(pyramid_fresh || settled >= u32(MAX_FRAMES_IN_FLIGHT)) do return false
	if cpu_visibility || !hiz_initialized || !camera_present do return false
	if pyramid_fresh && async_active do return false
	return true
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

// terrain_mesh_set copies the authored height field, LOD index templates and
// per-tile chunks into the renderer's staging state. The renderer then streams
// height pages to a bounded GPU pool by camera interest; the staging copy is the
// source, so a world far larger than the GPU pool still renders.
terrain_mesh_set :: proc(desc: ^Core.Terrain_Mesh_Desc) -> bool {
	if desc == nil do return false
	if !(desc.cell_size > 0) {
		log.warn("[BF_GPU] terrain rejected: non-positive cell size")
		return false
	}
	height_samples := int(desc.height_width) * int(desc.height_width)
	if height_samples <= 0 || desc.heights == nil do return false

	cells := u32(0)
	if desc.height_width > 0 do cells = desc.height_width - 1
	if cells == 0 do return false
	tile_cells := int(TERRAIN_TILE_CELLS)
	tile_axis := int((cells + u32(tile_cells) - 1) / u32(tile_cells))

	allocator := TERRAIN_MESH.allocator
	if allocator.procedure == nil do allocator = context.allocator
	heights := make([]f32, height_samples, allocator)
	copy(heights, desc.heights[:height_samples])

	indices, template := terrain_grid_build_template(allocator)
	if indices == nil {
		delete(heights, allocator)
		return false
	}
	chunks := terrain_grid_build_chunks(heights, int(desc.height_width), int(cells), tile_cells, tile_axis, template, allocator)
	if chunks == nil {
		delete(heights, allocator)
		delete(indices, allocator)
		return false
	}

	// Hash each page block so the upload step can skip unchanged pages.
	page_axis: int
	if cells > 0 do page_axis = int((cells + u32(TERRAIN_PAGE_CELLS) - 1) / u32(TERRAIN_PAGE_CELLS))
	page_hashes := make([]u64, page_axis * page_axis, allocator)
	for pz in 0 ..< page_axis {
		for px in 0 ..< page_axis {
			page_hashes[pz * page_axis + px] =
				terrain_page_hash(heights, int(desc.height_width), int(cells), px, pz)
		}
	}

	// Hash each far page's coarse block for the same dirty-skip.
	far_page_axis: int
	if cells > 0 do far_page_axis = int((cells + u32(TERRAIN_FAR_PAGE_CELLS) - 1) / u32(TERRAIN_FAR_PAGE_CELLS))
	far_hashes := make([]u64, far_page_axis * far_page_axis, allocator)
	for fpz in 0 ..< far_page_axis {
		for fpx in 0 ..< far_page_axis {
			far_hashes[fpz * far_page_axis + fpx] =
				terrain_far_page_hash(heights, int(desc.height_width), int(cells), fpx, fpz)
		}
	}

	signature := u64(14695981039346656037)
	for v in indices do terrain_hash_mix(&signature, u64(v))

	sync.mutex_lock(&TERRAIN_MESH.lock)
	TERRAIN_MESH.allocator = allocator
	delete(TERRAIN_MESH.heights, allocator)
	delete(TERRAIN_MESH.indices, allocator)
	delete(TERRAIN_MESH.chunks, allocator)
	delete(TERRAIN_PAGE_HASH, allocator)
	delete(TERRAIN_FAR_PAGE_HASH, allocator)
	TERRAIN_PAGE_HASH = page_hashes
	TERRAIN_PAGE_HASH_AXIS = page_axis
	TERRAIN_FAR_PAGE_HASH = far_hashes
	TERRAIN_FAR_PAGE_HASH_AXIS = far_page_axis
	TERRAIN_MESH.heights = heights
	TERRAIN_MESH.indices = indices
	TERRAIN_MESH.chunks = chunks
	TERRAIN_MESH.cells = cells
	TERRAIN_MESH.tile_axis = tile_axis
	TERRAIN_MESH.tile_cells = tile_cells
	TERRAIN_MESH.height_width = desc.height_width
	TERRAIN_MESH.cell_size = desc.cell_size
	TERRAIN_MESH.index_count = len(indices)
	TERRAIN_MESH.chunk_count = len(chunks)
	TERRAIN_MESH.origin = desc.origin
	TERRAIN_MESH.chunk_edge = f32(tile_cells) * desc.cell_size
	TERRAIN_MESH.lod_distance = desc.lod_distance
	TERRAIN_MESH.auto_lod = desc.auto_lod
	TERRAIN_MESH.index_signature = signature
	TERRAIN_MESH.revision += 1
	sync.mutex_unlock(&TERRAIN_MESH.lock)

	// Size the micro-decal layer to the authored footprint. Configure is a no-op
	// when the bounds did not move, so a sculpt revision keeps painted decals.
	span := f32(cells) * desc.cell_size
	res := u32(clamp(int(cells) * 2, int(TERRAIN_DECAL_MIN_RES), int(TERRAIN_DECAL_MAX_RES)))
	_ = terrain_decals_configure(desc.origin.x, desc.origin.z, span, res)
	return true
}

// terrain_grid_build_template builds the shared per-tile index template: one
// regular grid per doubling step (1..64) over a TERRAIN_TILE_CELLS square. Every
// tile and every LOD reuses it; Terrain.vert reconstructs the grid from cols.
@(private)
terrain_grid_build_template :: proc(allocator: mem.Allocator) -> (indices: []u32, tpl: Terrain_Lod_Template) {
	q := int(TERRAIN_TILE_CELLS)
	total := 0
	for l in 0 ..< TERRAIN_MESH_LOD_COUNT {
		seg := q >> uint(l)
		total += seg * seg * 6
	}
	indices = make([]u32, total, allocator)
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
	for l in 0 ..< TERRAIN_MESH_LOD_COUNT {
		step := 1 << uint(l)
		cols := q / step + 1
		tpl.first_index[l] = u32(n)
		for j in 0 ..< cols - 1 {
			for i in 0 ..< cols - 1 do emit(indices, &n, cols, i, j)
		}
		tpl.index_count[l] = u32(n) - tpl.first_index[l]
	}
	return indices, tpl
}

// terrain_grid_build_chunks partitions the authored square into fixed
// TERRAIN_TILE_CELLS tiles and scans each tile's heights for the cull AABB. The
// shared LOD template is assigned to every tile.
@(private)
terrain_grid_build_chunks :: proc(
	heights: []f32, width, cells, tile_cells, tile_axis: int,
	tpl: Terrain_Lod_Template, allocator: mem.Allocator,
) -> (chunks: []Terrain_Chunk) {
	chunks = make([]Terrain_Chunk, tile_axis * tile_axis, allocator)
	for tz in 0 ..< tile_axis {
		for tx in 0 ..< tile_axis {
			ox := tx * tile_cells
			oz := tz * tile_cells
			ex := min(tile_cells, cells - ox)
			ez := min(tile_cells, cells - oz)
			if ex <= 0 || ez <= 0 do continue
			min_y := f32(1e30)
			max_y := f32(-1e30)
			// Include the far edge row/col: a step-1 tile has vertices at
			// cells ox..ox+ex and oz..oz+ez (size is an extent, not a count).
			for lz in 0 ..< ez + 1 {
				row := (oz + lz) * width
				for lx in 0 ..< ex + 1 {
					h := heights[row + ox + lx]
					min_y = min(min_y, h)
					max_y = max(max_y, h)
				}
			}
			chunks[tz * tile_axis + tx] = Terrain_Chunk {
				coord       = {i32(tx), i32(tz)},
				size        = {u32(ex), u32(ez)},
				min_y       = min_y,
				max_y       = max_y,
				first_index = tpl.first_index,
				index_count = tpl.index_count,
			}
		}
	}
	return chunks
}

// terrain_mesh_edited reports a revision the render thread has not consumed.
// It is called at frame setup, before culling, so a sculpt edit cannot use the
// previous frame's terrain depth as an occluder.
@(private)
TERRAIN_EDITED_REVISION: u64

terrain_mesh_edited :: proc() -> bool {
	sync.mutex_lock(&TERRAIN_MESH.lock)
	revision := TERRAIN_MESH.revision
	sync.mutex_unlock(&TERRAIN_MESH.lock)
	if revision == TERRAIN_EDITED_REVISION do return false
	TERRAIN_EDITED_REVISION = revision
	return true
}

terrain_mesh_clear :: proc() {
	sync.mutex_lock(&TERRAIN_MESH.lock)
	delete(TERRAIN_MESH.heights, TERRAIN_MESH.allocator)
	delete(TERRAIN_MESH.indices, TERRAIN_MESH.allocator)
	delete(TERRAIN_MESH.chunks, TERRAIN_MESH.allocator)
	delete(TERRAIN_PAGE_HASH, TERRAIN_MESH.allocator)
	delete(TERRAIN_FAR_PAGE_HASH, TERRAIN_MESH.allocator)
	TERRAIN_PAGE_HASH = nil
	TERRAIN_PAGE_HASH_AXIS = 0
	TERRAIN_FAR_PAGE_HASH = nil
	TERRAIN_FAR_PAGE_HASH_AXIS = 0
	TERRAIN_MESH.heights = nil
	TERRAIN_MESH.indices = nil
	TERRAIN_MESH.chunks = nil
	TERRAIN_MESH.index_count = 0
	TERRAIN_MESH.chunk_count = 0
	TERRAIN_MESH.cells = 0
	TERRAIN_MESH.tile_axis = 0
	TERRAIN_MESH.height_width = 0
	TERRAIN_MESH.allocator = {}
	TERRAIN_MESH.revision += 1
	sync.mutex_unlock(&TERRAIN_MESH.lock)
	terrain_decals_clear()
}

// terrain_mesh_set_at / terrain_mesh_clear_at keep the renderer-service ABI
// (which is region-indexed) while the paged CDLOD renderer is single-instance:
// only instance 0 owns the terrain; other region indexes are rejected so the
// editor publishes just the active region.
terrain_mesh_set_at :: proc(index: int, desc: ^Core.Terrain_Mesh_Desc) -> bool {
	if index != 0 do return false
	return terrain_mesh_set(desc)
}

terrain_mesh_clear_at :: proc(index: int) {
	if index != 0 do return
	terrain_mesh_clear()
}

@(private)
terrain_mesh_active :: proc() -> bool {
	sync.mutex_lock(&TERRAIN_MESH.lock)
	active := TERRAIN_MESH.chunk_count > 0 && TERRAIN_MESH.index_count > 0 && len(TERRAIN_MESH.heights) > 0
	sync.mutex_unlock(&TERRAIN_MESH.lock)
	return active
}

@(private = "file")
terrain_hash_mix :: #force_inline proc(h: ^u64, v: u64) {
	h^ ~= v
	h^ *= 1099511628211
}

@(private = "file")
terrain_page_layout_signature :: proc(cells: u32, tile_axis: int) -> u64 {
	h := u64(14695981039346656037)
	terrain_hash_mix(&h, u64(cells))
	terrain_hash_mix(&h, u64(tile_axis))
	return h
}

@(private)
terrain_page_in_window :: proc(px, pz: i32) -> bool {
	return px >= TERRAIN_WINDOW_MIN_X && px < TERRAIN_WINDOW_MAX_X &&
		pz >= TERRAIN_WINDOW_MIN_Z && pz < TERRAIN_WINDOW_MAX_Z
}

@(private)
terrain_far_page_in_window :: proc(fpx, fpz: i32) -> bool {
	return fpx >= TERRAIN_FAR_WINDOW_MIN_X && fpx < TERRAIN_FAR_WINDOW_MAX_X &&
		fpz >= TERRAIN_FAR_WINDOW_MIN_Z && fpz < TERRAIN_FAR_WINDOW_MAX_Z
}

@(private)
terrain_residency_reset :: proc() {
	for &s in TERRAIN_PAGE_SLOTS do s = {}
	TERRAIN_WINDOW_MIN_X = 0
	TERRAIN_WINDOW_MIN_Z = 0
	TERRAIN_WINDOW_MAX_X = 0
	TERRAIN_WINDOW_MAX_Z = 0
	for &s in TERRAIN_FAR_SLOTS do s = {}
	TERRAIN_FAR_WINDOW_MIN_X = 0
	TERRAIN_FAR_WINDOW_MIN_Z = 0
	TERRAIN_FAR_WINDOW_MAX_X = 0
	TERRAIN_FAR_WINDOW_MAX_Z = 0
	TERRAIN_RESIDENCY_GENERATION += 1
}

// terrain_mesh_update_residency moves the resident page window to follow the
// camera and allocates/evicts page slots. A page that leaves the window keeps
// its slot for TERRAIN_PAGE_GRACE_FRAMES so small camera jitter does not
// re-upload it; under pressure the least-recently-used slot is reused instead.
// TERRAIN_RESIDENCY_GENERATION changes whenever the resident set changes, which
// is what resets the GPU LOD hysteresis state.
//
// `view_distance` is the runtime graphics view-distance setting (metres; <= 0
// disables the distance cull). The window is sized to cover it so a small view
// distance loads fewer pages and a large one loads the full supported block.
@(private)
terrain_mesh_update_residency :: proc(eye_x, eye_z, view_distance: f32, has_eye: bool) {
	sync.mutex_lock(&TERRAIN_MESH.lock)
	cells := TERRAIN_MESH.cells
	cell := TERRAIN_MESH.cell_size
	origin := TERRAIN_MESH.origin
	chunk_count := TERRAIN_MESH.chunk_count
	tile_axis := TERRAIN_MESH.tile_axis
	if cells == 0 || !(cell > 0) || chunk_count == 0 {
		sync.mutex_unlock(&TERRAIN_MESH.lock)
		return
	}

	signature := terrain_page_layout_signature(cells, tile_axis)
	if signature != TERRAIN_PAGE_LAYOUT {
		TERRAIN_PAGE_LAYOUT = signature
		terrain_residency_reset()
	}
	if !has_eye {
		sync.mutex_unlock(&TERRAIN_MESH.lock)
		return
	}

	page_axis := i32((cells + u32(TERRAIN_PAGE_CELLS) - 1) / u32(TERRAIN_PAGE_CELLS))
	if page_axis < 1 do page_axis = 1
	cam_px := clamp(i32(math.floor((eye_x - origin.x) / (cell * f32(TERRAIN_PAGE_CELLS)))), 0, page_axis - 1)
	cam_pz := clamp(i32(math.floor((eye_z - origin.z) / (cell * f32(TERRAIN_PAGE_CELLS)))), 0, page_axis - 1)

	// Size the window from the runtime view distance, in pages. One page of extra
	// margin each side keeps the eye's own (up to one-page offset) cell covered.
	axis := i32(TERRAIN_RESIDENT_PAGE_AXIS)
	if view_distance > 0 {
		page_world := cell * f32(TERRAIN_PAGE_CELLS)
		if page_world > 0 {
			half_pages := i32(math.ceil(view_distance / page_world)) + 1
			axis = clamp(2 * half_pages, 1, i32(TERRAIN_RESIDENT_PAGE_AXIS))
		}
	}
	half := axis / 2
	min_x := clamp(cam_px - half, 0, max(0, page_axis - axis))
	min_z := clamp(cam_pz - half, 0, max(0, page_axis - axis))
	max_x := min(min_x + axis, page_axis)
	max_z := min(min_z + axis, page_axis)

	if min_x != TERRAIN_WINDOW_MIN_X || min_z != TERRAIN_WINDOW_MIN_Z ||
	   max_x != TERRAIN_WINDOW_MAX_X || max_z != TERRAIN_WINDOW_MAX_Z {
		TERRAIN_WINDOW_MIN_X = min_x
		TERRAIN_WINDOW_MIN_Z = min_z
		TERRAIN_WINDOW_MAX_X = max_x
		TERRAIN_WINDOW_MAX_Z = max_z
		TERRAIN_RESIDENCY_GENERATION += 1
	}

	frame := TERRAIN_RESIDENCY_FRAME + 1
	TERRAIN_RESIDENCY_FRAME = frame
	for &s in TERRAIN_PAGE_SLOTS {
		if s.valid && terrain_page_in_window(s.px, s.pz) do s.last_used = frame
	}

	for pz in min_z ..< max_z {
		for px in min_x ..< max_x {
			found := false
			for &s in TERRAIN_PAGE_SLOTS {
				if s.valid && s.px == px && s.pz == pz {
					found = true
					break
				}
			}
			if found do continue

			slot := -1
			for &s, i in TERRAIN_PAGE_SLOTS {
				if !s.valid {
					slot = i
					break
				}
			}
			if slot < 0 {
				oldest := -1
				oldest_used := ~u64(0)
				for &s, i in TERRAIN_PAGE_SLOTS {
					if terrain_page_in_window(s.px, s.pz) do continue
					if s.last_used < oldest_used {
						oldest_used = s.last_used
						oldest = i
					}
				}
				if oldest < 0 {
					for &s, i in TERRAIN_PAGE_SLOTS {
						if s.last_used < oldest_used {
							oldest_used = s.last_used
							oldest = i
						}
					}
				}
				if oldest >= 0 {
					TERRAIN_PAGE_SLOTS[oldest] = {}
					slot = oldest
				}
			}
			if slot < 0 do break
			TERRAIN_PAGE_SLOTS[slot] = {valid = true, px = px, pz = pz, last_used = frame}
			TERRAIN_RESIDENCY_GENERATION += 1
		}
	}

	for &s in TERRAIN_PAGE_SLOTS {
		if !s.valid || terrain_page_in_window(s.px, s.pz) do continue
		if frame - s.last_used > TERRAIN_PAGE_GRACE_FRAMES {
			s = {}
			TERRAIN_RESIDENCY_GENERATION += 1
		}
	}

	// Far tier residency: a coarse page window that follows the camera. Far pages
	// are cheap, so there is no grace ring; a page outside the window is freed so
	// the coarse pool stays exactly window-sized and its generation only changes
	// when the far chunk list must be rebuilt (never on camera jitter inside a
	// far page).
	{
		far_axis_world := i32((cells + u32(TERRAIN_FAR_PAGE_CELLS) - 1) / u32(TERRAIN_FAR_PAGE_CELLS))
		if far_axis_world < 1 do far_axis_world = 1
		far_world := cell * f32(TERRAIN_FAR_PAGE_CELLS)
		cam_fpx := clamp(
			i32(math.floor((eye_x - origin.x) / far_world)), 0, far_axis_world - 1,
		)
		cam_fpz := clamp(
			i32(math.floor((eye_z - origin.z) / far_world)), 0, far_axis_world - 1,
		)
		faxis := min(i32(TERRAIN_FAR_PAGE_AXIS), far_axis_world)
		fhalf := faxis / 2
		fmin_x := clamp(cam_fpx - fhalf, 0, max(0, far_axis_world - faxis))
		fmin_z := clamp(cam_fpz - fhalf, 0, max(0, far_axis_world - faxis))
		fmax_x := min(fmin_x + faxis, far_axis_world)
		fmax_z := min(fmin_z + faxis, far_axis_world)
		if fmin_x != TERRAIN_FAR_WINDOW_MIN_X || fmin_z != TERRAIN_FAR_WINDOW_MIN_Z ||
		   fmax_x != TERRAIN_FAR_WINDOW_MAX_X || fmax_z != TERRAIN_FAR_WINDOW_MAX_Z {
			TERRAIN_FAR_WINDOW_MIN_X = fmin_x
			TERRAIN_FAR_WINDOW_MIN_Z = fmin_z
			TERRAIN_FAR_WINDOW_MAX_X = fmax_x
			TERRAIN_FAR_WINDOW_MAX_Z = fmax_z
			TERRAIN_FAR_GENERATION += 1
		}
		TERRAIN_FAR_FRAME += 1
		far_frame := TERRAIN_FAR_FRAME
		for &s in TERRAIN_FAR_SLOTS {
			if s.valid && terrain_far_page_in_window(s.px, s.pz) {
				s.last_used = far_frame
				continue
			}
			if s.valid {
				s = {}
				TERRAIN_FAR_GENERATION += 1
			}
		}
		for fpz in fmin_z ..< fmax_z {
			for fpx in fmin_x ..< fmax_x {
				found := false
				for &s in TERRAIN_FAR_SLOTS {
					if s.valid && s.px == fpx && s.pz == fpz {
						found = true
						break
					}
				}
				if found do continue
				slot := -1
				for &s, i in TERRAIN_FAR_SLOTS {
					if !s.valid {
						slot = i
						break
					}
				}
				if slot < 0 do break
				TERRAIN_FAR_SLOTS[slot] = {valid = true, px = fpx, pz = fpz, last_used = far_frame}
				TERRAIN_FAR_GENERATION += 1
			}
		}
	}
	sync.mutex_unlock(&TERRAIN_MESH.lock)
}

// terrain_mesh_stats snapshots the streaming residency for the editor's page
// inspector: resident height pages, the follow window's page extent, resident
// chunk descriptors and the bounded GPU height memory. It only reads state the
// upload and residency steps maintain, so it is safe to call between frames.
terrain_mesh_stats :: proc(out: ^Core.Terrain_Stats) {
	if out == nil do return
	out^ = {}

	sync.mutex_lock(&TERRAIN_MESH.lock)
	world_chunks := u32(max(TERRAIN_MESH.chunk_count, 0))
	sync.mutex_unlock(&TERRAIN_MESH.lock)

	resident := u32(0)
	for s in TERRAIN_PAGE_SLOTS {
		if s.valid do resident += 1
	}

	resident_chunks := u32(0)
	if slot := int(VULKAN_STATE.frame_index); slot >= 0 && slot < MAX_FRAMES_IN_FLIGHT {
		resident_chunks = DEBUG_STATE.terrain_slot_chunk_count[slot]
	}

	page_bytes := u64(TERRAIN_PAGE_SAMPLES) * u64(size_of(f32))
	out^ = Core.Terrain_Stats {
		resident_pages  = resident,
		page_cap        = u32(TERRAIN_RESIDENT_PAGE_CAP),
		window_pages_x  = u32(max(TERRAIN_WINDOW_MAX_X - TERRAIN_WINDOW_MIN_X, 0)),
		window_pages_z  = u32(max(TERRAIN_WINDOW_MAX_Z - TERRAIN_WINDOW_MIN_Z, 0)),
		resident_chunks = resident_chunks,
		world_chunks    = world_chunks,
		lod_count       = u32(TERRAIN_MESH_LOD_COUNT),
		page_bytes      = page_bytes,
		resident_bytes  = page_bytes * u64(resident),
	}
}

// terrain_page_hash hashes a page's block exactly as terrain_page_extract reads
// it, so the upload step can tell whether a page's GPU content actually changed
// and skip re-uploading it. The apron samples are included: an edit on a page
// boundary dirties both neighbours.
terrain_page_hash :: proc(src: []f32, src_width, cells, px, pz: int) -> u64 {
	h := u64(14695981039346656037)
	block_x0 := px * TERRAIN_PAGE_CELLS - TERRAIN_PAGE_APRON
	block_z0 := pz * TERRAIN_PAGE_CELLS - TERRAIN_PAGE_APRON
	for lz in 0 ..< TERRAIN_PAGE_WIDTH {
		gz := clamp(block_z0 + lz, 0, cells)
		row := gz * src_width
		for lx in 0 ..< TERRAIN_PAGE_WIDTH {
			gx := clamp(block_x0 + lx, 0, cells)
			terrain_hash_mix(&h, u64(transmute(u32) src[row + gx]))
		}
	}
	return h
}

// terrain_page_extract fills dst with one page's height block plus apron from the
// authored whole-world grid. Samples outside the world clamp to the edge, so the
// blocks at the world boundary duplicate their last row/column and every page is
// self-contained for sampling and central-difference normals.
terrain_page_extract :: proc(src: []f32, src_width, cells, px, pz: int, dst: []f32) {
	block_x0 := px * TERRAIN_PAGE_CELLS - TERRAIN_PAGE_APRON
	block_z0 := pz * TERRAIN_PAGE_CELLS - TERRAIN_PAGE_APRON
	for lz in 0 ..< TERRAIN_PAGE_WIDTH {
		gz := clamp(block_z0 + lz, 0, cells)
		row := gz * src_width
		drow := lz * TERRAIN_PAGE_WIDTH
		for lx in 0 ..< TERRAIN_PAGE_WIDTH {
			gx := clamp(block_x0 + lx, 0, cells)
			dst[drow + lx] = src[row + gx]
		}
	}
}

// terrain_far_page_hash hashes a far page's coarse block exactly as
// terrain_far_page_extract reads it (every TERRAIN_FAR_STEP cells plus a
// one-sample apron), so an edit re-uploads only the far pages whose samples move.
terrain_far_page_hash :: proc(src: []f32, src_width, cells, fpx, fpz: int) -> u64 {
	h := u64(14695981039346656037)
	block_x0 := fpx * TERRAIN_FAR_PAGE_CELLS - TERRAIN_FAR_STEP * TERRAIN_PAGE_APRON
	block_z0 := fpz * TERRAIN_FAR_PAGE_CELLS - TERRAIN_FAR_STEP * TERRAIN_PAGE_APRON
	for lz in 0 ..< TERRAIN_FAR_WIDTH {
		gz := clamp(block_z0 + lz * TERRAIN_FAR_STEP, 0, cells)
		row := gz * src_width
		for lx in 0 ..< TERRAIN_FAR_WIDTH {
			gx := clamp(block_x0 + lx * TERRAIN_FAR_STEP, 0, cells)
			terrain_hash_mix(&h, u64(transmute(u32) src[row + gx]))
		}
	}
	return h
}

// terrain_far_page_extract fills dst with one far page's coarse block: samples
// every TERRAIN_FAR_STEP cells with a one-sample (TERRAIN_FAR_STEP cell) apron, so
// Terrain.vert can sample neighbours for normals and the CDLOD morph.
terrain_far_page_extract :: proc(src: []f32, src_width, cells, fpx, fpz: int, dst: []f32) {
	block_x0 := fpx * TERRAIN_FAR_PAGE_CELLS - TERRAIN_FAR_STEP * TERRAIN_PAGE_APRON
	block_z0 := fpz * TERRAIN_FAR_PAGE_CELLS - TERRAIN_FAR_STEP * TERRAIN_PAGE_APRON
	for lz in 0 ..< TERRAIN_FAR_WIDTH {
		gz := clamp(block_z0 + lz * TERRAIN_FAR_STEP, 0, cells)
		row := gz * src_width
		drow := lz * TERRAIN_FAR_WIDTH
		for lx in 0 ..< TERRAIN_FAR_WIDTH {
			gx := clamp(block_x0 + lx * TERRAIN_FAR_STEP, 0, cells)
			dst[drow + lx] = src[row + gx]
		}
	}
}

// terrain_far_page_minmax returns the coarse block's height range for the far
// chunk AABB (culling / Hi-Z bounds). It includes the apron, which only widens
// the box conservatively.
terrain_far_page_minmax :: proc(src: []f32, src_width, cells, fpx, fpz: int) -> (min_y, max_y: f32) {
	min_y = 1e30
	max_y = -1e30
	block_x0 := fpx * TERRAIN_FAR_PAGE_CELLS - TERRAIN_FAR_STEP * TERRAIN_PAGE_APRON
	block_z0 := fpz * TERRAIN_FAR_PAGE_CELLS - TERRAIN_FAR_STEP * TERRAIN_PAGE_APRON
	for lz in 0 ..< TERRAIN_FAR_WIDTH {
		gz := clamp(block_z0 + lz * TERRAIN_FAR_STEP, 0, cells)
		row := gz * src_width
		for lx in 0 ..< TERRAIN_FAR_WIDTH {
			gx := clamp(block_x0 + lx * TERRAIN_FAR_STEP, 0, cells)
			v := src[row + gx]
			if v < min_y do min_y = v
			if v > max_y do max_y = v
		}
	}
	return
}

// terrain_mesh_upload_slot streams the resident pages this frame slot lacks into
// its height page pool, uploads the shared LOD index template when it changed and
// builds the resident chunk descriptors the GPU cull consumes. Only in-window
// pages contribute chunks, so the chunk budget stays bounded.
@(private)
terrain_mesh_upload_slot :: proc(slot: int) -> (chunk_count: u32, ok: bool) {
	st := &DEBUG_STATE
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return 0, false
	if st.terrain_index_mapped[slot] == nil ||
	   st.terrain_height_mapped[slot] == nil ||
	   st.terrain_root_mapped[slot] == nil ||
	   st.terrain_chunk_mapped[slot] == nil {
		return 0, false
	}

	sync.mutex_lock(&TERRAIN_MESH.lock)
	revision := TERRAIN_MESH.revision
	if TERRAIN_MESH.index_count == 0 || TERRAIN_MESH.chunk_count == 0 || len(TERRAIN_MESH.heights) == 0 {
		sync.mutex_unlock(&TERRAIN_MESH.lock)
		return 0, true
	}

	nindices := min(TERRAIN_MESH.index_count, TERRAIN_INDEX_CAP)
	if st.terrain_slot_index_signature[slot] != TERRAIN_MESH.index_signature {
		dst_indices := cast([^]u32)st.terrain_index_mapped[slot]
		for i in 0 ..< nindices do dst_indices[i] = TERRAIN_MESH.indices[i]
		st.terrain_slot_index_signature[slot] = TERRAIN_MESH.index_signature
		_ = vma.FlushAllocation(
			VULKAN_STATE.allocator,
			st.terrain_index_buffers[slot].allocation,
			0,
			vk.DeviceSize(u64(nindices) * u64(size_of(u32))),
		)
	}

	dst_heights := cast([^]f32)st.terrain_height_mapped[slot]
	src_width := int(TERRAIN_MESH.height_width)
	cells := int(TERRAIN_MESH.cells)
	tile_axis := TERRAIN_MESH.tile_axis
	page_tiles := TERRAIN_PAGE_TILES
	page_cells := TERRAIN_PAGE_CELLS
	hash_axis := TERRAIN_PAGE_HASH_AXIS
	page_hashes := TERRAIN_PAGE_HASH

	for &s, si in TERRAIN_PAGE_SLOTS {
		if !s.valid || !terrain_page_in_window(s.px, s.pz) do continue
		hash := u64(0)
		if hash_axis > 0 {
			pi := int(s.pz) * hash_axis + int(s.px)
			if pi >= 0 && pi < len(page_hashes) do hash = page_hashes[pi]
		}
		if st.terrain_slot_page_hash[slot][si] == hash &&
		   st.terrain_slot_page_coord[slot][si].x == s.px &&
		   st.terrain_slot_page_coord[slot][si].y == s.pz {
			continue
		}
		base := si * TERRAIN_PAGE_SAMPLES
		terrain_page_extract(
			TERRAIN_MESH.heights, src_width, cells,
			int(s.px), int(s.pz),
			dst_heights[base:base + TERRAIN_PAGE_SAMPLES],
		)
		st.terrain_slot_page_hash[slot][si] = hash
		st.terrain_slot_page_coord[slot][si] = {s.px, s.pz}
		_ = vma.FlushAllocation(
			VULKAN_STATE.allocator,
			st.terrain_height_buffers[slot].allocation,
			vk.DeviceSize(u64(base) * u64(size_of(f32))),
			vk.DeviceSize(u64(TERRAIN_PAGE_SAMPLES) * u64(size_of(f32))),
		)
	}

	// Far pages: coarse blocks appended after the near pool in the same buffer.
	far_hash_axis := TERRAIN_FAR_PAGE_HASH_AXIS
	far_hashes := TERRAIN_FAR_PAGE_HASH
	for &s, si in TERRAIN_FAR_SLOTS {
		if !s.valid || !terrain_far_page_in_window(s.px, s.pz) do continue
		hash := u64(0)
		if far_hash_axis > 0 {
			pi := int(s.pz) * far_hash_axis + int(s.px)
			if pi >= 0 && pi < len(far_hashes) do hash = far_hashes[pi]
		}
		if st.terrain_slot_far_hash[slot][si] == hash &&
		   st.terrain_slot_far_coord[slot][si].x == s.px &&
		   st.terrain_slot_far_coord[slot][si].y == s.pz {
			continue
		}
		base := TERRAIN_FAR_POOL_BASE + si * TERRAIN_FAR_SAMPLES
		terrain_far_page_extract(
			TERRAIN_MESH.heights, src_width, cells,
			int(s.px), int(s.pz),
			dst_heights[base:base + TERRAIN_FAR_SAMPLES],
		)
		st.terrain_slot_far_hash[slot][si] = hash
		st.terrain_slot_far_coord[slot][si] = {s.px, s.pz}
		_ = vma.FlushAllocation(
			VULKAN_STATE.allocator,
			st.terrain_height_buffers[slot].allocation,
			vk.DeviceSize(u64(base) * u64(size_of(f32))),
			vk.DeviceSize(u64(TERRAIN_FAR_SAMPLES) * u64(size_of(f32))),
		)
	}

	chunks_dirty := st.terrain_slot_chunk_generation[slot] != TERRAIN_RESIDENCY_GENERATION ||
		st.terrain_slot_chunk_revision[slot] != revision
	n := 0
	if chunks_dirty {
		dst_chunks := cast([^]Terrain_Cull_Chunk)st.terrain_chunk_mapped[slot]
		for &s, si in TERRAIN_PAGE_SLOTS {
			if !s.valid || !terrain_page_in_window(s.px, s.pz) do continue
			block_x0 := i32(s.px) * i32(page_cells) - i32(TERRAIN_PAGE_APRON)
			block_z0 := i32(s.pz) * i32(page_cells) - i32(TERRAIN_PAGE_APRON)
			for tz in 0 ..< page_tiles {
				tile_z := int(s.pz) * page_tiles + tz
				if tile_z < 0 || tile_z >= tile_axis do continue
				for tx in 0 ..< page_tiles {
					tile_x := int(s.px) * page_tiles + tx
					if tile_x < 0 || tile_x >= tile_axis do continue
					ci := tile_z * tile_axis + tile_x
					if ci >= TERRAIN_MESH.chunk_count do continue
					if n >= TERRAIN_CHUNK_CAP do break
					src := &TERRAIN_MESH.chunks[ci]
					dst_chunks[n] = Terrain_Cull_Chunk {
						coord       = src.coord,
						size        = src.size,
						min_y       = src.min_y,
						max_y       = src.max_y,
						first_index = src.first_index,
						index_count = src.index_count,
						page        = {i32(si) * i32(TERRAIN_PAGE_SAMPLES), block_x0, block_z0, i32(TERRAIN_PAGE_WIDTH)},
					}
					n += 1
				}
				if n >= TERRAIN_CHUNK_CAP do break
			}
			if n >= TERRAIN_CHUNK_CAP do break
		}
		st.terrain_slot_chunk_count[slot] = u32(n)
	} else {
		// Nothing in the resident set changed; the buffer already holds this list.
		n = int(st.terrain_slot_chunk_count[slot])
	}

	// Far chunks are page-sized and appended after the near list. They rebuild
	// whenever the near list does (so the offset stays valid), the far window
	// moves, or the authored heights change.
	far_dirty := chunks_dirty ||
		st.terrain_slot_far_generation[slot] != TERRAIN_FAR_GENERATION ||
		st.terrain_slot_far_revision[slot] != revision
	far_n := 0
	if far_dirty {
		dst_chunks := cast([^]Terrain_Cull_Chunk)st.terrain_chunk_mapped[slot]
		template := &TERRAIN_MESH.chunks[0]
		for &s, si in TERRAIN_FAR_SLOTS {
			if !s.valid || !terrain_far_page_in_window(s.px, s.pz) do continue
			if n + far_n >= TERRAIN_CHUNK_CAP do break
			min_y, max_y := terrain_far_page_minmax(
				TERRAIN_MESH.heights, src_width, cells, int(s.px), int(s.pz),
			)
			block_x0 := i32(s.px) * i32(TERRAIN_FAR_PAGE_CELLS) - i32(TERRAIN_FAR_STEP * TERRAIN_PAGE_APRON)
			block_z0 := i32(s.pz) * i32(TERRAIN_FAR_PAGE_CELLS) - i32(TERRAIN_FAR_STEP * TERRAIN_PAGE_APRON)
			dst_chunks[n + far_n] = Terrain_Cull_Chunk {
				coord       = {s.px, s.pz},
				size        = {u32(TERRAIN_FAR_PAGE_CELLS), u32(TERRAIN_FAR_PAGE_CELLS)},
				min_y       = min_y,
				max_y       = max_y,
				first_index = template.first_index,
				index_count = template.index_count,
				page        = {i32(TERRAIN_FAR_POOL_BASE + si * TERRAIN_FAR_SAMPLES), block_x0, block_z0, i32(TERRAIN_FAR_WIDTH)},
			}
			far_n += 1
		}
		st.terrain_slot_far_count[slot] = u32(far_n)
	} else {
		far_n = int(st.terrain_slot_far_count[slot])
	}

	total := n + far_n
	root := cast(^Terrain_Root)st.terrain_root_mapped[slot]
	root.heights = u64(st.terrain_height_buffers[slot].device_address)
	root.nodes = u64(st.terrain_node_buffers[slot].device_address)
	root.mesh = {
		TERRAIN_MESH.origin.x, TERRAIN_MESH.origin.z,
		TERRAIN_MESH.cell_size, f32(TERRAIN_PAGE_WIDTH),
	}
	terrain_decals_upload_slot(slot, root)
	sync.mutex_unlock(&TERRAIN_MESH.lock)

	_ = vma.FlushAllocation(
		VULKAN_STATE.allocator,
		st.terrain_root_buffers[slot].allocation,
		0,
		TERRAIN_ROOT_BYTES,
	)
	if chunks_dirty && n > 0 {
		_ = vma.FlushAllocation(
			VULKAN_STATE.allocator,
			st.terrain_chunk_buffers[slot].allocation,
			0,
			vk.DeviceSize(u64(n) * u64(size_of(Terrain_Cull_Chunk))),
		)
	}
	if far_dirty && far_n > 0 {
		_ = vma.FlushAllocation(
			VULKAN_STATE.allocator,
			st.terrain_chunk_buffers[slot].allocation,
			vk.DeviceSize(u64(n) * u64(size_of(Terrain_Cull_Chunk))),
			vk.DeviceSize(u64(far_n) * u64(size_of(Terrain_Cull_Chunk))),
		)
	}
	if chunks_dirty {
		st.terrain_slot_chunk_generation[slot] = TERRAIN_RESIDENCY_GENERATION
		st.terrain_slot_chunk_revision[slot] = revision
	}
	if far_dirty {
		st.terrain_slot_far_generation[slot] = TERRAIN_FAR_GENERATION
		st.terrain_slot_far_revision[slot] = revision
	}
	return u32(total), true
}

// terrain_distance_to_aabb is the distance from `eye` to the nearest point of the
// box. The runtime view-distance cull and LOD use it (not the centre), so a large
// tile is not culled or coarsened just because its centre is far.
terrain_distance_to_aabb :: proc(eye: mth.Vec3, bmin, bmax: mth.Vec3) -> f32 {
	dx := max(max(bmin.x - eye.x, 0), eye.x - bmax.x)
	dy := max(max(bmin.y - eye.y, 0), eye.y - bmax.y)
	dz := max(max(bmin.z - eye.z, 0), eye.z - bmax.z)
	return math.sqrt(dx * dx + dy * dy + dz * dz)
}

// terrain_lod_from_distance maps a distance to the LOD whose doubling band
// contains it. `lod0_distance` is the LOD0 band in metres; LOD l covers
// (lod0*2^(l-1), lod0*2^l]. The last level is open-ended.
terrain_lod_from_distance :: proc(distance, lod0_distance: f32, lod_count: int) -> int {
	if lod_count <= 1 || !(lod0_distance > 0) do return 0
	lod := 0
	threshold := lod0_distance
	for lod + 1 < lod_count && distance > threshold {
		threshold *= 2
		lod += 1
	}
	return lod
}

// Hysteresis band applied to the runtime LOD thresholds: +/-10% so a chunk on a
// boundary does not flick between two levels as the camera drifts.
TERRAIN_LOD_HYSTERESIS :: f32(0.1)

// terrain_lod_with_hysteresis is terrain_lod_from_distance with a dead band. It
// steps at most one level per call: coarsening requires distance >
// boundary*(1+band), refining requires distance < boundary*(1-band).
terrain_lod_with_hysteresis :: proc(
	distance, lod0_distance: f32,
	current, lod_count: int,
	band: f32,
) -> int {
	cur := clamp(current, 0, max(lod_count - 1, 0))
	raw := terrain_lod_from_distance(distance, lod0_distance, lod_count)
	if band <= 0 || cur == raw do return raw
	if raw > cur {
		// Boundary between `cur` and `cur+1`.
		up := lod0_distance * f32(u32(1) << uint(cur))
		return distance > up * (1 + band) ? cur + 1 : cur
	}
	// raw < cur: boundary between `cur-1` and `cur`.
	down := lod0_distance * f32(u32(1) << uint(cur - 1))
	return distance < down * (1 - band) ? cur - 1 : cur
}

// Terrain_Runtime_Config is the per-frame terrain draw policy derived from
// GPU_Runtime_Settings so a menu change applies live. An unconfigured runtime
// (`use_runtime == false`) falls back to the authored mesh LOD distance.
Terrain_Runtime_Config :: struct {
	hidden:        bool, // terrain_quality == .Off
	use_runtime:   bool, // LOD override on (terrain_lod0_chunks > 0)
	view_distance: f32,  // metres; <= 0 disables the distance cull
	lod0_chunks:   f32,  // LOD0 band in chunk units
	lod_count:     u32,
}

// Node lookup uses the indirect command's firstInstance (gl_InstanceIndex), so
// non-zero firstInstance must be supported by indirect draws. Almost all
// hardware has it; warn once and skip terrain if not.
@(private)
TERRAIN_FIRST_INSTANCE_WARNED: bool

// terrain_runtime_config snapshots the current runtime terrain policy. The
// runtime settings carry only the quality off-switch and the view distance now,
// so LOD comes from the authored `lod_distance` (auto_lod): every published LOD
// level is available and distance doubling coarsens it.
terrain_runtime_config :: proc(settings: ^GPU_Runtime_Settings) -> Terrain_Runtime_Config {
	if settings == nil do return {}
	return Terrain_Runtime_Config {
		hidden        = settings.terrain_quality == u8(Core.Terrain_Quality.Off),
		use_runtime   = false,
		view_distance = settings.terrain_view_distance,
		lod0_chunks   = 0,
		lod_count     = u32(TERRAIN_MESH_LOD_COUNT),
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

// terrain_mesh_prepare_frame stages this frame's uploaded pages and publishes the
// candidate command capacity. The per-chunk cull itself runs on the GPU in the
// culling pass (terrain_mesh_record_gpu_cull), so the host no longer writes the
// indirect args.
terrain_mesh_prepare_frame :: proc() {
	st := &DEBUG_STATE
	slot := int(VULKAN_STATE.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return
	st.terrain_slot_draw_count[slot] = 0
	st.terrain_slot_hzb_compacted[slot] = false
	st.terrain_slot_prepass_compacted[slot] = false
	st.terrain_slot_upload_ok[slot] = false
	st.terrain_slot_cull_built[slot] = false
	if !terrain_mesh_active() do return
	if st.terrain_args_mapped[slot] == nil do return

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

	// Keep residency around the active camera, then stream the pages this frame
	// slot lacks. The GPU cull and the draw read the same uploaded set.
	eye_x, eye_z: f32
	has_eye := false
	if cam_index := int(gpu.frame_active_camera); cam_index >= 0 && cam_index < len(gpu.cameras.data) {
		eye_x = gpu.cameras.data[cam_index].eye.x
		eye_z = gpu.cameras.data[cam_index].eye.z
		has_eye = true
	}
	terrain_mesh_update_residency(eye_x, eye_z, cfg.view_distance, has_eye)

	nchunks, upload_ok := terrain_mesh_upload_slot(slot)
	if !upload_ok do return
	st.terrain_slot_upload_ok[slot] = true
	st.terrain_slot_draw_count[slot] = nchunks
	// A changed resident set shifts the chunk indices the hysteresis state is keyed
	// by, so clear it for this slot.
	if st.terrain_slot_residency_gen[slot] != TERRAIN_RESIDENCY_GENERATION {
		st.terrain_slot_residency_gen[slot] = TERRAIN_RESIDENCY_GENERATION
		st.terrain_slot_reset_lod[slot] = true
	}
}

// terrain_mesh_record_gpu_cull runs TerrainCull.comp to build this frame's
// frustum / distance / LOD selected candidate list. It resolves the camera from
// ctx.cullCameraEntity, so the CullingBounds freeze pins terrain to the frozen
// frustum. It runs every culling pass (a two-pass chain rebuilds identical
// candidates) so its GPU counters survive the per-pass stats reset; only the
// final pass commits the hysteresis state.
@(private)
terrain_mesh_record_gpu_cull :: proc(
	cmd: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	gpu: ^GPU_Scene,
	commit_state: bool,
) -> bool {
	if cmd == {} || frame == nil || gpu == nil do return false
	if !terrain_mesh_active() do return false
	st := &DEBUG_STATE
	slot := int(VULKAN_STATE.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false
	if !st.terrain_slot_upload_ok[slot] do return false
	near_count := st.terrain_slot_chunk_count[slot]
	far_count := st.terrain_slot_far_count[slot]
	if near_count == 0 && far_count == 0 {
		st.terrain_slot_cull_built[slot] = true
		return true
	}

	cfg := terrain_runtime_config(&gpu.settings)
	if cfg.hidden {
		st.terrain_slot_cull_built[slot] = true
		return true
	}
	if st.terrain_chunk_buffers[slot].buffer == {} ||
	   st.terrain_args_buffers[slot].buffer == {} ||
	   st.terrain_node_buffers[slot].buffer == {} ||
	   st.terrain_bounds_buffers[slot].buffer == {} ||
	   st.terrain_candidate_count_buffers[slot].buffer == {} ||
	   st.terrain_lod_buffers[slot].buffer == {} {
		return false
	}

	sync.mutex_lock(&TERRAIN_MESH.lock)
	origin := TERRAIN_MESH.origin
	edge := TERRAIN_MESH.chunk_edge
	cell := TERRAIN_MESH.cell_size
	authored_lod := TERRAIN_MESH.lod_distance
	auto_lod := TERRAIN_MESH.auto_lod
	sync.mutex_unlock(&TERRAIN_MESH.lock)

	lod0_distance := cfg.lod0_chunks * edge
	lod_count := clamp(cfg.lod_count, 1, u32(TERRAIN_MESH_LOD_COUNT))
	tile_cells := int(edge / cell + 0.5)
	if tile_cells < 1 do tile_cells = 1
	band_unit := f32(0)
	if cfg.use_runtime && lod0_distance > 0 {
		band_unit = lod0_distance
	} else if authored_lod > 0 {
		band_unit = authored_lod
	}

	// The cull's adjacency grid is local to the resident window: 8 pages of 8
	// tiles is exactly TERRAIN_TILE_AXIS_MAX.
	grid_min_x := u32(max(TERRAIN_WINDOW_MIN_X, 0)) * u32(TERRAIN_PAGE_TILES)
	grid_min_z := u32(max(TERRAIN_WINDOW_MIN_Z, 0)) * u32(TERRAIN_PAGE_TILES)
	grid_min := (grid_min_x & 0xFFFF) | ((grid_min_z & 0xFFFF) << 16)

	// Inscribed radius of the near window; far chunks closer than this (or than
	// the runtime view distance, whichever is smaller) are skipped so the coarse
	// tier only fills beyond the detailed one.
	near_axis := min(
		TERRAIN_WINDOW_MAX_X - TERRAIN_WINDOW_MIN_X,
		TERRAIN_WINDOW_MAX_Z - TERRAIN_WINDOW_MIN_Z,
	)
	near_radius := f32(max(near_axis, 0)) * f32(TERRAIN_PAGE_CELLS) * cell * 0.5

	flags: u32
	if cfg.use_runtime do flags |= 1
	if auto_lod do flags |= 2
	if gpu.settings.frustum_culling do flags |= 4
	if st.terrain_slot_reset_lod[slot] do flags |= 8
	if commit_state do flags |= 16

	pc := PC_Terrain_Cull {
		frame_global_context_buffer_addr = frame.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		chunks_addr                      = u64(st.terrain_chunk_buffers[slot].device_address),
		args_addr                        = u64(st.terrain_args_buffers[slot].device_address),
		nodes_addr                       = u64(st.terrain_node_buffers[slot].device_address),
		bounds_addr                      = u64(st.terrain_bounds_buffers[slot].device_address),
		candidate_count_addr             = u64(st.terrain_candidate_count_buffers[slot].device_address),
		lod_state_addr                   = u64(st.terrain_lod_buffers[slot].device_address),
		chunk_count                      = near_count,
		lod_count                        = lod_count,
		flags                            = flags,
		origin_x                         = origin.x,
		origin_z                         = origin.z,
		cell_size                        = cell,
		grid_min                         = grid_min,
		tile_cells                       = f32(tile_cells),
		authored_lod                     = authored_lod,
		lod0_distance                    = lod0_distance,
		band_unit                        = band_unit,
		view_distance                    = cfg.view_distance,
		far_offset                       = near_count,
		far_count                        = far_count,
		near_radius                      = near_radius,
	}
	// One workgroup owns the whole terrain so the CDLOD adjacency relax can run in
	// shared memory.
	if !vulkan_culling_dispatch_terrain_cull(cmd, &pc, slot, 1) do return false
	// Make the candidate args / bounds / count visible to the compaction.
	vulkan_culling_barrier_compute_to_compute(cmd)
	st.terrain_slot_reset_lod[slot] = false
	st.terrain_slot_cull_built[slot] = true
	return true
}

// terrain_mesh_compact_against_hzb compacts the candidate args built by
// TerrainCull.comp against the bound Hi-Z pyramid into `dest_args`, bumping
// `dest_count`. The prepass and shade passes use separate destination buffers so
// the temporal prepass list never clobbers the shade pass's fresh list.
@(private)
terrain_mesh_compact_against_hzb :: proc(
	cmd: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	dest_args: Vulkan_Buffer,
	dest_count: Vulkan_Buffer,
) -> bool {
	if cmd == {} || frame == nil do return false
	st := &DEBUG_STATE
	slot := int(VULKAN_STATE.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false

	count := st.terrain_slot_draw_count[slot]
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

	// Reset the draw count as a transfer op so no thread races the reset.
	vk.CmdFillBuffer(cmd, dest_count.buffer, 0, 4, 0)
	indirect_count_barrier(cmd, {.TRANSFER}, {.TRANSFER_WRITE}, {.COMPUTE_SHADER}, {.SHADER_READ, .SHADER_WRITE})

	pc := PC_Terrain_HZB {
		frame_global_context_buffer_addr = frame.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		source_args_addr                 = u64(st.terrain_args_buffers[slot].device_address),
		bounds_addr                      = u64(st.terrain_bounds_buffers[slot].device_address),
		dest_args_addr                   = u64(dest_args.device_address),
		draw_count_addr                  = u64(dest_count.device_address),
		candidate_count_addr             = u64(st.terrain_candidate_count_buffers[slot].device_address),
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

// terrain_mesh_record_hzb_cull compacts this frame's GPU-built terrain candidates
// against the freshly built Hi-Z pyramid for the shading draw. Runs inside the
// shade culling compute chain before the traditional pass; on success the draw
// uses vkCmdDrawIndexedIndirectCount.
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
	if st.terrain_slot_hzb_compacted[slot] do return true
	if !terrain_mesh_compact_against_hzb(
		cmd,
		frame,
		st.terrain_compact_args_buffers[slot],
		st.terrain_count_buffers[slot],
	) {
		return false
	}
	st.terrain_slot_hzb_compacted[slot] = true
	return true
}

// terrain_mesh_record_prepass_hzb_cull is the temporal (N-1) counterpart: it
// compacts the same candidates against the resident previous-frame pyramid for
// the depth prepass only. The shade pass later recompacts against this frame's
// fresh pyramid, so the two lists stay independent.
@(private)
terrain_mesh_record_prepass_hzb_cull :: proc(cmd: vk.CommandBuffer, frame: ^Frame_Context_State) -> bool {
	if cmd == {} || frame == nil do return false
	if renderer_get_culling_debug_frozen() do return false
	if !TERRAIN_HZB_ALLOWED do return false
	if !terrain_mesh_active() do return false
	st := &DEBUG_STATE
	slot := int(VULKAN_STATE.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false
	if st.terrain_slot_prepass_compacted[slot] do return true
	if !terrain_mesh_compact_against_hzb(
		cmd,
		frame,
		st.terrain_prepass_compact_args_buffers[slot],
		st.terrain_prepass_count_buffers[slot],
	) {
		return false
	}
	st.terrain_slot_prepass_compacted[slot] = true
	return true
}

// terrain_prepass_compact_ready reports whether the prepass draw should use the
// temporally compacted args instead of the raw candidate list.
terrain_prepass_compact_ready :: proc(compacted: bool, args_ready, count_ready: bool) -> bool {
	return compacted && args_ready && count_ready
}

// terrain_mesh_record draws the mega mesh. It uploads the revision, binds the
// shared index buffer and issues one draw over the frame's prepared args.
@(private)
terrain_mesh_record_indirect :: proc(cmd: vk.CommandBuffer) -> bool {
	st := &DEBUG_STATE
	slot := int(VULKAN_STATE.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false
	if !st.terrain_slot_upload_ok[slot] do return false
	// The GPU cull must have published this frame's count before the draw reads it.
	if !st.terrain_slot_cull_built[slot] do return false
	if st.terrain_index_buffers[slot].buffer == {} || st.terrain_args_buffers[slot].buffer == {} do return false

	command_count := st.terrain_slot_draw_count[slot]
	if command_count == 0 do return true

	// Draw from the compacted list when the Hi-Z compaction ran, otherwise from
	// the candidate list. Both publish a GPU-resident count, so the draw is a
	// DrawIndexedIndirectCount with `command_count` as the upper bound.
	use_compact := st.terrain_slot_hzb_compacted[slot] &&
		st.terrain_compact_args_buffers[slot].buffer != {} &&
		st.terrain_count_buffers[slot].buffer != {}
	args_buffer := use_compact ? st.terrain_compact_args_buffers[slot].buffer : st.terrain_args_buffers[slot].buffer
	count_buffer := use_compact ? st.terrain_count_buffers[slot].buffer : st.terrain_candidate_count_buffers[slot].buffer
	if count_buffer == {} do return false

	gpu := &MODULE_STATE_VALUE.gpu
	camera_index := int(gpu.frame_active_camera)
	if camera_index < 0 || camera_index >= len(gpu.cameras.data) do return false
	camera := &gpu.cameras.data[camera_index]

	debug_code := terrain_debug_code()
	layout, bound := terrain_mesh_bind_pipeline(cmd, slot, debug_code)
	if !bound do return false

	mat: Terrain_Material
	terrain_material_snapshot(&mat)
	pc := PC_Terrain {
		terrain_buffer_addr = u64(st.terrain_root_buffers[slot].device_address),
		eye_xy             = {camera.eye.x, camera.eye.y},
		view_proj          = camera.view_proj_vulkan,
		vertex_count       = 0,
		eye_z              = camera.eye.z,
		debug_view         = u64(debug_code),
		material0          = {mat.base_color.x, mat.base_color.y, mat.base_color.z, mat.grid_spacing},
		material1          = {mat.grid_strength, TERRAIN_SUN.x, TERRAIN_SUN.y, TERRAIN_SUN.z},
	}
	vk.CmdPushConstants(cmd, layout, {.VERTEX, .FRAGMENT}, 0, u32(size_of(PC_Terrain)), transmute([^]u8)&pc)
	vk.CmdBindIndexBuffer(cmd, st.terrain_index_buffers[slot].buffer, 0, .UINT32)
	vk.CmdDrawIndexedIndirectCount(
		cmd,
		args_buffer,
		0,
		count_buffer,
		0,
		command_count,
		u32(size_of(GPU_Indirect_Command)),
	)
	return true
}

// terrain_mesh_record_depth_prepass draws the frustum-visible terrain depth
// into the Hi-Z prepass render scope. It uses the temporally compacted args when
// the temporal prepass cull ran, otherwise the raw candidate list, and the
// depth-only terrain pipeline, so the heightfield contributes occluders to this
// frame's pyramid without shading.
@(private)
terrain_mesh_record_depth_prepass :: proc(cmd: vk.CommandBuffer) -> bool {
	st := &DEBUG_STATE
	if cmd == {} || st.terrain_depth_pipeline == nil do return false
	slot := int(VULKAN_STATE.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false
	if !st.terrain_slot_upload_ok[slot] do return false
	if !st.terrain_slot_cull_built[slot] do return false
	if st.terrain_index_buffers[slot].buffer == {} || st.terrain_args_buffers[slot].buffer == {} do return false
	if st.terrain_candidate_count_buffers[slot].buffer == {} do return false

	command_count := st.terrain_slot_draw_count[slot]
	if command_count == 0 do return true

	use_compact := terrain_prepass_compact_ready(
		st.terrain_slot_prepass_compacted[slot],
		st.terrain_prepass_compact_args_buffers[slot].buffer != {},
		st.terrain_prepass_count_buffers[slot].buffer != {},
	)
	args_buffer := use_compact ? st.terrain_prepass_compact_args_buffers[slot].buffer : st.terrain_args_buffers[slot].buffer
	count_buffer := use_compact ? st.terrain_prepass_count_buffers[slot].buffer : st.terrain_candidate_count_buffers[slot].buffer

	gpu := &MODULE_STATE_VALUE.gpu
	camera_index := int(gpu.frame_active_camera)
	if camera_index < 0 || camera_index >= len(gpu.cameras.data) do return false
	camera := &gpu.cameras.data[camera_index]

	pipeline, layout := vulkan_pipeline_vk(st.terrain_depth_pipeline)
	if pipeline == {} || layout == {} do return false

	vk.CmdBindPipeline(cmd, .GRAPHICS, pipeline)
	pc := PC_Terrain {
		terrain_buffer_addr = u64(st.terrain_root_buffers[slot].device_address),
		eye_xy             = {camera.eye.x, camera.eye.y},
		view_proj          = camera.view_proj_vulkan,
		eye_z              = camera.eye.z,
	}
	vk.CmdPushConstants(cmd, layout, {.VERTEX, .FRAGMENT}, 0, u32(size_of(PC_Terrain)), transmute([^]u8)&pc)
	vk.CmdBindIndexBuffer(cmd, st.terrain_index_buffers[slot].buffer, 0, .UINT32)
	vk.CmdDrawIndexedIndirectCount(
		cmd,
		args_buffer,
		0,
		count_buffer,
		0,
		command_count,
		u32(size_of(GPU_Indirect_Command)),
	)
	return true
}

// terrain_mesh_record_overdraw replays the same indirect commands into the
// additive overdraw target. The args were built earlier in the frame.
@(private)
terrain_mesh_record_overdraw :: proc(cmd: vk.CommandBuffer) -> bool {
	st := &DEBUG_STATE
	slot := int(VULKAN_STATE.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false
	if st.terrain_overdraw_pipeline == nil do return false
	command_count := st.terrain_slot_draw_count[slot]
	if command_count == 0 do return false
	if !st.terrain_slot_upload_ok[slot] do return false
	if !st.terrain_slot_cull_built[slot] do return false
	if st.terrain_index_buffers[slot].buffer == {} || st.terrain_args_buffers[slot].buffer == {} do return false

	// Mirror the main draw's arg source: the compacted list + count when the Hi-Z
	// compaction ran, otherwise the candidate args + candidate count.
	use_compact := st.terrain_slot_hzb_compacted[slot] &&
		st.terrain_compact_args_buffers[slot].buffer != {} &&
		st.terrain_count_buffers[slot].buffer != {}
	args_buffer := use_compact ? st.terrain_compact_args_buffers[slot].buffer : st.terrain_args_buffers[slot].buffer
	count_buffer := use_compact ? st.terrain_count_buffers[slot].buffer : st.terrain_candidate_count_buffers[slot].buffer
	if count_buffer == {} do return false

	pipeline, layout := vulkan_pipeline_vk(st.terrain_overdraw_pipeline)
	if pipeline == {} || layout == {} do return false

	gpu := &MODULE_STATE_VALUE.gpu
	camera_index := int(gpu.frame_active_camera)
	if camera_index < 0 || camera_index >= len(gpu.cameras.data) do return false
	camera := &gpu.cameras.data[camera_index]

	vk.CmdBindPipeline(cmd, .GRAPHICS, pipeline)
	pc := PC_Terrain {
		terrain_buffer_addr = u64(st.terrain_root_buffers[slot].device_address),
		eye_xy             = {camera.eye.x, camera.eye.y},
		view_proj          = camera.view_proj_vulkan,
		vertex_count       = 0,
		eye_z              = camera.eye.z,
	}
	vk.CmdPushConstants(cmd, layout, {.VERTEX, .FRAGMENT}, 0, u32(size_of(PC_Terrain)), transmute([^]u8)&pc)
	vk.CmdBindIndexBuffer(cmd, st.terrain_index_buffers[slot].buffer, 0, .UINT32)
	vk.CmdDrawIndexedIndirectCount(
		cmd,
		args_buffer,
		0,
		count_buffer,
		0,
		command_count,
		u32(size_of(GPU_Indirect_Command)),
	)
	return true
}
