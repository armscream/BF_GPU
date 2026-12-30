// BF_GPU/Terrain.odin
//
// World-anchored CDLOD quadtree terrain. The editor publishes the authored height
// field; the renderer walks a per-instance quadtree of world-anchored square
// chunks whose size scales with their step. Each level keeps one camera-windowed
// height block; leaves partition the authored square and carry a tight AABB.
// TerrainCull.comp frustum-culls the leaves (AABB) and emits one indirect command,
// node and AABB each; Terrain.vert samples the height block. LOD seams stay
// watertight two ways: a height-only geomorph (each vertex eases its Y toward the
// parent lattice as the eye recedes, completing exactly at the LOD switch, with XZ
// world-fixed) and a morph-aware per-edge weld (a fine edge follows the coarser
// neighbour's rendered edge). The authored mesh, indices and per-tile chunk lists
// are not consumed: the quadtree generates its own topology and height sampling
// from the single height field.

package BF_GPU

import "base:runtime"
import "core:fmt"
import "core:log"
import "core:math"
import "core:mem"
import "core:os"
import "core:strconv"
import "core:sync"
import "core:thread"
import "core:time"
import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"
import mth "../../Core/BF_Math"
import Core "../../Core"

// World-anchored quadtree terrain (CDLOD). The authored square is partitioned by
// a quadtree of square chunks: a level-L chunk is TERRAIN_CHUNK_QUADS quads of
// step 2^L cells, so every chunk of every level shares one index template. Chunks
// are anchored to the world grid, never to the camera. LOD is chosen by planar
// distance and the height field is sampled from a per-level camera-windowed block;
// only the sample indices move with the camera, never the base XZ positions a chunk
// derives from its own origin and step. The quadtree is balanced
// (terrain_clip_balance): adjacent leaves differ by at most one level, which bounds
// the morph-aware weld band and the morph chord to a single LOD step. The
// height-only geomorph keeps the LOD switch height-continuous; because it moves
// only Y and derives its weight from the shared vertex position, it does not slide
// the surface sideways and cannot crack a shared edge.
TERRAIN_CHUNK_QUADS  :: 32
TERRAIN_CLIP_APRON   :: 2
// Height-block window per LOD, in cells of that level. A level-L leaf is a child
// of a subdivided parent (side 2*side_L) whose split distance is
// subdivide*2*side_L*jitter_scale, so its far vertex can reach
// side_L*(2*subdivide*(1+dither) + 2) from the eye; the morph/weld scan then reads
// TERRAIN_MORPH_SCAN_MARGIN samples past it. The window must cover that whole
// reach after the centre is rounded to a sample, or far leaves sample a clamped
// block edge and shear/pop as the window recentres under camera motion.
//
// The factor 7 below is 2*TERRAIN_LOD_SUBDIVIDE_MAX*(1+TERRAIN_LOD_DITHER) + 2 for
// the current 2.0 / 0.25 live values (see the #asserts next to those constants).
TERRAIN_CLIP_HALF    :: TERRAIN_CHUNK_QUADS * 7 + TERRAIN_MORPH_SCAN_MARGIN + 1
#assert(TERRAIN_CLIP_HALF + TERRAIN_CLIP_APRON == 235) // shader TERRAIN_CLIP_CENTER_OFFSET
TERRAIN_CLIP_GRID    :: 2 * TERRAIN_CLIP_HALF
TERRAIN_CLIP_WIDTH   :: TERRAIN_CLIP_GRID + 1 + 2 * TERRAIN_CLIP_APRON
TERRAIN_CLIP_SAMPLES :: TERRAIN_CLIP_WIDTH * TERRAIN_CLIP_WIDTH
// The per-level ring offset is packed into the high 16 bits of the chunk edge
// fields (low 16 bits are the two coarser-neighbour levels per axis).
#assert(TERRAIN_CLIP_WIDTH <= 65536)
// One dirty record per in-flight frame is enough for a slot to catch up; beyond
// that the slot falls back to a full block upload.
TERRAIN_DIRTY_HISTORY :: MAX_FRAMES_IN_FLIGHT + 1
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
// Open-addressing leaf index capacity: a power of two comfortably above the chunk
// cap so the previous build's leaf set can be probed in O(1) with < 50% load.
TERRAIN_LEAF_SLOTS      :: 2 * TERRAIN_CHUNK_CAP

// Worlds no larger than this render as a static full-resolution block grid (no
// LOD, no camera-dependent rebuild). It is deliberately small: above it the real
// quadtree runs and coarsens with distance, which is what gives LOD at scale.
// Every world at or below this fits one height block and the chunk cap.
TERRAIN_UNIFORM_MAX_CELLS :: 192
// Shared chunk topologies: a TERRAIN_CHUNK_QUADS^2 quad grid plus the halved
// grids used when a leaf coarser than the render-chunk cap is emitted as split x
// split sub-chunks. All topologies are concatenated largest-first in one index
// buffer; the first section (offset 0) is the full 32x32 grid.
TERRAIN_INDEX_CAP       :: 6 * (32 * 32 + 16 * 16 + 8 * 8 + 4 * 4 + 2 * 2 + 1 * 1)
#assert(TERRAIN_CHUNK_QUADS == 32)
#assert(TERRAIN_INDEX_CAP == 8190)
// Block-sample margin the per-chunk AABB scan adds around a leaf's footprint. The
// height-only geomorph eases a vertex toward a coarser neighbour's rendered edge,
// which is a bilinear combination of coarse-parent lattice samples up to a couple
// of block samples outside the leaf; the scan must include them or the AABB can be
// too tight and cull a visible chunk.
TERRAIN_MORPH_SCAN_MARGIN :: 8
// Maximum LOD-level imbalance a node may have against a coarser neighbour and still
// use its tight per-node AABB. The per-node scan's TERRAIN_MORPH_SCAN_MARGIN samples
// cover one coarse step (2^imbalance block samples) per level of imbalance, so eight
// samples covers up to three levels. TerrainBuild.comp mirrors this as `level + 3u`:
// beyond that it falls back to the whole-level range, which spans the level's entire
// height and can never be Hi-Z culled. The stateless GPU leaf predicate leaves at most
// this much imbalance (pinned by terrain_gpu_predicate_imbalance_bounded).
TERRAIN_AABB_MAX_IMBALANCE :: 3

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

// terrain_lod_jitter is a deterministic per-node dither in [0,1). It is mirrored
// exactly by lod_jitter in TerrainBuild.comp and testbuild_subdivided so the CPU
// reference build and the GPU build select the same dithered boundary.
@(private)
terrain_lod_jitter :: #force_inline proc(level, ix, iz: int) -> f32 {
	h := u32(ix) * u32(73856093) ~ u32(iz) * u32(19349663) ~ u32(level) * u32(83492791)
	return f32(h & 1023) / 1023.0
}

// terrain_lod_jitter_scale scales a node's split distance so its LOD boundary is
// stochastic rather than a coherent ring (see TERRAIN_LOD_DITHER).
@(private)
terrain_lod_jitter_scale :: #force_inline proc(level, ix, iz: int) -> f32 {
	return 1.0 + TERRAIN_LOD_DITHER * (2.0 * terrain_lod_jitter(level, ix, iz) - 1.0)
}

// Quadtree LOD selection: a node subdivides when the camera is nearer than
// TERRAIN_LOD_SUBDIVIDE * its side, measured as planar (XZ) distance to the node
// square. Larger values keep the *finer* LOD farther out (more chunks, lower
// screen-space quad size); smaller values coarsen sooner (fewer chunks). The band
// a level covers is [subdivide*side, 2*subdivide*side], so a quad at the switch
// projects to (side/32)/(subdivide*side) = 1/(32*subdivide) radians. 0.35 -> ~5 deg
// per quad (the old baseline); 2 -> ~0.9 deg (dense far field); 0.5 (the default)
// -> ~3.6 deg, which keeps the levels grading while cutting distant triangulation
// enough to stop the far field dominating vertex and fragment work. Selection runs
// only when the camera crosses a cell, so the leaf set is stable in between. LOD
// seams are closed
// in Terrain.vert two ways: a height-only geomorph eases each vertex's Y (XZ fixed)
// from its own lattice toward the parent lattice with a weight derived from the
// shared vertex position (so the switch is height-continuous and no shared edge
// cracks), and a morph-aware per-edge weld makes a fine edge follow the coarser
// neighbour's rendered edge. (The per-build leaf set is kept to reuse cached AABBs
// and to keep the outer view ring from popping.)
// Highest live LOD subdivide ratio the fixed-size windowed height store supports.
// The window is sized from this (TERRAIN_CLIP_HALF), and terrain_runtime_config
// clamps the project/editor value to it.
TERRAIN_LOD_SUBDIVIDE_MAX :: 2.0
// Default split ratio. It sets the screen-space size of a quad at the LOD switch
// (1/(32*ratio) radians, ~0.9 deg at 2.0), i.e. a near-constant quad size at every
// distance. 2.0 kept distant terrain as finely tessellated as the near field, which
// is the vertex/overdraw cost this default trades down: 0.5 makes a switch quad
// ~3.6x coarser per axis (16x fewer triangles) while the dithered boundaries and the
// geomorph still grade the levels. Retune with terrain_seam_vertices_watertight_curved:
// intermediate ratios can expose a latent multi-level weld crack that 0.5 avoids.
TERRAIN_LOD_SUBDIVIDE    :: 0.5
// Live value from project/editor settings. Defaults to the compile-time constant;
// terrain_mesh_prepare_frame refreshes it from GPU_Runtime_Settings each frame and
// a change re-triggers the clip rebuild (see terrain_clip_up_to_date).
TERRAIN_LOD_SUBDIVIDE_RUNTIME: f32 = TERRAIN_LOD_SUBDIVIDE
// Live finest LOD level to emit, derived from the effective subdivide ratio. Level
// 0 samples every authored cell; level n samples every 2^n cells, so the near mesh
// coarsens uniformly (4^n fewer triangles) as the mesh detail slider is lowered or
// a preset applies a negative bias. Clamped per instance to the world's max level.
TERRAIN_LOD_BASE_LEVEL_RUNTIME: u32 = 0
// Live chunk-size cap (cells, 0 = auto); the debug overlay and build use the same
// value so their leaf sets match. Refreshed each frame with the LOD knobs.
TERRAIN_CHUNK_CELLS_RUNTIME: u32 = 0
// Selection hysteresis: a node that was a leaf in the previous build must be this
// fraction of the subdivide distance before it splits, so a camera hovering at a
// threshold cannot make it toggle every frame (visible flicker). terrain_clip_balance
// still splits a held node when a neighbour is two or more levels finer, so
// hysteresis can never widen the static weld band.
TERRAIN_LOD_HYSTERESIS   :: 0.8
// Dithered LOD boundary. Each node's split distance is scaled by
// 1 + TERRAIN_LOD_DITHER * (2*hash(level,ix,iz) - 1) so a level's outer edge is a
// jagged, stochastic ring instead of one coherent circle that visibly pops/pulses
// under camera motion. The jitter is deterministic per node (no temporal flicker)
// and is mirrored byte-for-byte in TerrainBuild.comp and the test predicate.
TERRAIN_LOD_DITHER       :: 0.25
// The height window is sized from the maximum values below; keep TERRAIN_CLIP_HALF
// in sync if either is raised past 2.0 / 0.25.
#assert(TERRAIN_LOD_SUBDIVIDE_MAX <= 2.0)
#assert(TERRAIN_LOD_DITHER <= 0.25)
#assert(TERRAIN_LOD_SUBDIVIDE <= TERRAIN_LOD_SUBDIVIDE_MAX)
// Fraction of the view distance drawn *beyond* it as a coarse ring. The ring puts
// the quadtree's outer boundary past the fog cutoff, so leaves appearing or
// disappearing there are hidden; a previously emitted leaf is also kept one more
// ring so a camera hovering at the cutoff cannot toggle it every update.
TERRAIN_VIEW_MARGIN    :: 0.1

// GPU-driven build. The quadtree leaf set is selected and emitted on the GPU by
// TerrainBuild.comp from a per-level height store, so a camera cell-crossing runs no
// CPU traversal. Small worlds keep the full pyramid (uploaded once per revision, no
// per-crossing work); worlds over TERRAIN_GPU_BUILD_MAX_CELLS use the camera-windowed
// store (O(1) memory) instead of the CPU fallback. This is the default at runtime; set
// BF_GPU_TERRAIN_GPU_BUILD=0 to force the CPU reference build. tiled/streamed pages
// with a budgeted upload for the 40 km reach are the remaining step.
TERRAIN_GPU_BUILD_ENV_READ: bool
TERRAIN_GPU_BUILD_ENV: bool
// Largest world (cells) the GPU path holds as a full per-level pyramid. Above this the
// pyramid would not fit, so the build uses the camera-windowed store instead.
TERRAIN_GPU_BUILD_MAX_CELLS :: 1536
// Worst-case pyramid sample count for TERRAIN_GPU_BUILD_MAX_CELLS (sum of
// (cells/2^L + 1)^2 for L = 0..max_level; 1536 needs 3,151,639). Rounded up; the CPU
// and GPU height buffers are sized to this when the pyramid may run.
TERRAIN_PYRAMID_SAMPLES_MAX :: 3_300_000

@(private)
terrain_gpu_build_enabled :: proc() -> bool {
	if !TERRAIN_GPU_BUILD_ENV_READ {
		TERRAIN_GPU_BUILD_ENV_READ = true
		value := os.get_env("BF_GPU_TERRAIN_GPU_BUILD", context.allocator)
		defer delete(value)
		// Explicit env wins both ways; otherwise default ON at runtime and OFF under the
		// test runner (the CPU reference build is the unit-tested oracle).
		switch {
		case value == "0" || value == "off" || value == "false":
			TERRAIN_GPU_BUILD_ENV = false
		case value == "1" || value == "on" || value == "true":
			TERRAIN_GPU_BUILD_ENV = true
		case:
			TERRAIN_GPU_BUILD_ENV = !ODIN_TEST
		}
	}
	return TERRAIN_GPU_BUILD_ENV
}

// terrain_gpu_window_enabled forces the camera-windowed height store for the GPU
// build on every world (BF_GPU_TERRAIN_GPU_WINDOW). A windowed block per level is O(1)
// memory (TERRAIN_CLIP_SAMPLES each), so the GPU build works at any world size. It is
// also the default for worlds above TERRAIN_GPU_BUILD_MAX_CELLS, which otherwise fell
// back to the CPU traversal. Small worlds keep the full pyramid (no per-crossing
// rebuild). Both stores use the same vertex-shader `page` layout, so seam/morph math
// is unchanged.
TERRAIN_GPU_WINDOW_ENV_READ: bool
TERRAIN_GPU_WINDOW_ENV: bool

@(private)
terrain_gpu_window_enabled :: proc() -> bool {
	if !TERRAIN_GPU_WINDOW_ENV_READ {
		TERRAIN_GPU_WINDOW_ENV_READ = true
		value := os.get_env("BF_GPU_TERRAIN_GPU_WINDOW", context.allocator)
		defer delete(value)
		TERRAIN_GPU_WINDOW_ENV = value == "1" || value == "on" || value == "true"
	}
	return TERRAIN_GPU_WINDOW_ENV
}

// terrain_pyramid_samples is the exact sample count of a world's per-level pyramid.
@(private)
terrain_pyramid_samples :: proc(cells: int) -> int {
	if cells <= 0 do return 0
	total := 0
	for l in 0 ..= terrain_clip_max_level_for_cells(cells) {
		step := 1 << uint(l)
		w := cells / step + 1
		total += w * w
	}
	return total
}

TERRAIN_INDEX_BYTES  :: vk.DeviceSize(size_of(u32) * TERRAIN_INDEX_CAP)
TERRAIN_ARGS_BYTES   :: vk.DeviceSize(size_of(GPU_Indirect_Command) * TERRAIN_CHUNK_CAP)
// Per-leaf AABB cache. The GPU build reads a tight AABB per node from a small node
// grid around the window centre, plus a conservative whole-block AABB used when a
// neighbour is more than one LOD coarser or the node is outside the tight grid.
TERRAIN_AABB_CACHE_RADIUS :: 6
TERRAIN_AABB_CACHE_WIDTH  :: 2 * TERRAIN_AABB_CACHE_RADIUS + 1
TERRAIN_AABB_CACHE_FLOATS :: TERRAIN_AABB_CACHE_WIDTH * TERRAIN_AABB_CACHE_WIDTH * 2
TERRAIN_AABB_WIDE_FLOATS  :: 2
TERRAIN_AABB_LEVEL_FLOATS :: TERRAIN_AABB_CACHE_FLOATS + TERRAIN_AABB_WIDE_FLOATS
TERRAIN_AABB_TOTAL_FLOATS :: TERRAIN_CLIP_LEVELS * TERRAIN_AABB_LEVEL_FLOATS
// Dense per-node AABB store for the full-pyramid GPU path (worlds at or below
// TERRAIN_GPU_BUILD_MAX_CELLS). The camera-windowed cache above only covers a small
// node grid around the eye; the pyramid cannot rebuild it per cell crossing, so it
// used to fall back to the whole level's height range. That range spans the entire
// world, so every chunk's occlusion AABB was world-tall and terrain behind hills was
// never rejected. The pyramid is static, so here every node's tight AABB is
// precomputed once per revision and indexed by absolute node coordinates instead.
TERRAIN_AABB_DENSE_MAX_AXIS :: (TERRAIN_GPU_BUILD_MAX_CELLS + TERRAIN_CHUNK_QUADS - 1) / TERRAIN_CHUNK_QUADS
TERRAIN_AABB_DENSE_LEVEL_STRIDE :: TERRAIN_AABB_DENSE_MAX_AXIS * TERRAIN_AABB_DENSE_MAX_AXIS * 2
TERRAIN_AABB_DENSE_TOTAL_FLOATS :: TERRAIN_CLIP_LEVELS * TERRAIN_AABB_DENSE_LEVEL_STRIDE
// These are mirrored verbatim in TerrainBuild.comp. Keep the literals in sync.
#assert(TERRAIN_AABB_DENSE_MAX_AXIS == 48)
#assert(TERRAIN_AABB_DENSE_LEVEL_STRIDE == 4608)
#assert(TERRAIN_AABB_DENSE_TOTAL_FLOATS == 46_080)
// One height buffer holds either the camera-windowed per-level blocks (CPU path) or
// the full per-level pyramid (GPU path); sized for the larger pyramid. The windowed
// AABB cache and the dense pyramid AABB store live after the height store so no
// push-constant field is needed beyond the dense-mode flag.
TERRAIN_HEIGHT_STORE_SAMPLES :: max(TERRAIN_CLIP_SAMPLES * TERRAIN_CLIP_LEVELS, TERRAIN_PYRAMID_SAMPLES_MAX)
#assert(TERRAIN_HEIGHT_STORE_SAMPLES == TERRAIN_PYRAMID_SAMPLES_MAX)
TERRAIN_AABB_BASE     :: TERRAIN_HEIGHT_STORE_SAMPLES
TERRAIN_AABB_DENSE_BASE :: TERRAIN_AABB_BASE + TERRAIN_AABB_TOTAL_FLOATS
#assert(TERRAIN_AABB_DENSE_BASE == 3_303_400) // shader TERRAIN_AABB_DENSE_BASE
TERRAIN_HEIGHT_BYTES  :: vk.DeviceSize(size_of(f32) * (TERRAIN_HEIGHT_STORE_SAMPLES + TERRAIN_AABB_TOTAL_FLOATS + TERRAIN_AABB_DENSE_TOTAL_FLOATS))
TERRAIN_NODE_BYTES   :: vk.DeviceSize(size_of(Terrain_Node) * TERRAIN_CHUNK_CAP)
TERRAIN_ROOT_BYTES   :: vk.DeviceSize(size_of(Terrain_Root))

// Terrain-as-occludee. Bounds is two vec4s (min.xyz, max.xyz) so the std430
// stride matches TerrainBoundsBuffer in TerrainHzbCulling.comp.
Terrain_HZB_Bounds :: struct {
	min: [4]f32,
	max: [4]f32,
}

TERRAIN_BOUNDS_BYTES :: vk.DeviceSize(size_of(Terrain_HZB_Bounds) * TERRAIN_CHUNK_CAP)

// Terrain_Cull_Chunk is one world-anchored render chunk. `coord` is its world
// cell origin, `size` its cell extent, `step` its sample spacing and `segments`
// its quads per axis (TERRAIN_CHUNK_QUADS, or fewer for a sub-chunk split out of
// a leaf coarser than the chunk-size cap).
// `edges_x`/`edges_z` pack the *coarser* neighbour level per edge (two u8 each:
// low byte = -axis edge, high byte = +axis edge; 0 = no coarser neighbour). A
// chunk welds such an edge's height onto the coarser neighbour's rendered (morphed)
// edge so the shared edge is watertight; only Y moves, and only as a function of
// world position, so the surface never slides sideways with the eye.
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
	edges_x:     u32,    // coarser neighbour level: byte0 = -X edge, byte1 = +X edge (0 = none)
	edges_z:     u32,    // coarser neighbour level: byte0 = -Z edge, byte1 = +Z edge (0 = none)
	// Per-edge perpendicular context of the coarse neighbour across each edge:
	// each 16-bit edge word has two bytes (negative/positive endpoint along the
	// edge); every endpoint byte packs a 4-bit perpendicular weld band level (low
	// nibble) and a 4-bit corner-chain terminal level (high nibble), used to match
	// it at multi-LOD corners. meta_x low16 = -X edge, high16 = +X edge; meta_z
	// low/high = -Z/+Z.
	meta_x:      u32,
	meta_z:      u32,
	pad0:        u32,
	pad1:        u32,
}

// The GLSL std430 mirror (TerrainBuild.comp / TerrainCull.comp) is 16-byte
// aligned and 80 bytes; keep Odin at that size so array strides match.
#assert(size_of(Terrain_Cull_Chunk) == 80)

TERRAIN_CHUNK_DESC_BYTES :: vk.DeviceSize(size_of(Terrain_Cull_Chunk) * TERRAIN_CHUNK_CAP)

// Terrain_Cull_Debug_Record is a debug-only per-candidate record for the
// CullingBounds overlay: the chunk's world-cell coord and whether it survived the
// Hi-Z occlusion test. The cull writes coord + visible=1 at its candidate slot;
// the Hi-Z pass clears `visible` for a rejected candidate. Record [0] of each
// instance slice is unused; the slot at TERRAIN_CHUNK_CAP carries the candidate
// count in coord.x so the CPU knows how many records are live this frame. The
// buffer is host-visible: the overlay reads it back (one slot reuse stale).
Terrain_Cull_Debug_Record :: struct {
	coord:   [2]i32,
	visible: u32,
	_pad:    u32,
}
#assert(size_of(Terrain_Cull_Debug_Record) == 16)
TERRAIN_CULL_DEBUG_RECORDS       :: TERRAIN_CHUNK_CAP + 1
TERRAIN_CULL_DEBUG_COUNT_SLOT    :: TERRAIN_CHUNK_CAP
TERRAIN_CULL_DEBUG_BYTES         :: vk.DeviceSize(size_of(Terrain_Cull_Debug_Record) * TERRAIN_CULL_DEBUG_RECORDS)
TERRAIN_CULL_DEBUG_TOTAL_BYTES   :: TERRAIN_CULL_DEBUG_BYTES * TERRAIN_MAX_INSTANCES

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
	// GPU build: when use_build_count != 0 the cull reads the leaf count from
	// build_count_addr (written by TerrainBuild.comp) instead of chunk_count.
	build_count_addr:                 u64,
	use_build_count:                  u32,
	// Debug-only CullingBounds readback. debug_addr is this instance's slice of
	// Terrain_Cull_Debug_Record; debug_enabled is 0 when the buffer is unavailable.
	debug_addr:                       u64,
	debug_enabled:                    u32,
}

#assert(size_of(PC_Terrain_Cull) == 120) // shader TerrainCullPC layout

// TerrainBuild.comp push constant. One dispatch per quadtree level emits that level's
// leaves. Heights are read from level `level`'s grid (`height_base`/`height_width`,
// sample spacing `step`). The layout matches the GLSL struct exactly.
PC_Terrain_Build :: struct {
	heights_addr:  u64,
	chunks_addr:   u64,
	count_addr:    u64,
	origin_x:      f32,
	origin_z:      f32,
	cell_size:     f32,
	eye_x:         f32,
	eye_z:         f32,
	view_distance: f32,
	subdivide:     f32,
	// ring_x/ring_z are the level block's physical ring offsets (samples); the
	// block is a ring so a rebuild only rewrites the newly exposed strips.
	ring_x:        i32,
	ring_z:        i32,
	// base_level is the finest LOD level to emit, derived from the effective mesh
	// detail (slider + preset bias). max_chunk_level is the render-chunk size cap:
	// a leaf coarser than it is emitted as split x split sub-chunks of that size
	// so far LOD levels still cull tightly instead of straddling the frustum.
	base_level:      u32,
	max_chunk_level: u32,
	cells:         u32,
	level:         u32,
	n_axis:        u32,
	max_level:     u32,
	height_base:   u32,
	height_width:  u32,
	step:          u32,
	segments:      u32,
	index_count:   u32,
	// node_x0/node_z0 select the dispatched sub-grid (bounded to the leaf band), so
	// the per-frame dispatch stays O(1) regardless of world size. height_block_x0/z0
	// are the level window's world-cell origin (0 for the full pyramid).
	node_x0:          i32,
	node_z0:          i32,
	height_block_x0:  i32,
	height_block_z0:  i32,
	// dither scales the LOD split distance by a per-node hash (TERRAIN_LOD_DITHER),
	// mirroring terrain_lod_jitter_scale so the GPU and CPU builds agree.
	dither:           f32,
	// aabb_dense selects the full-pyramid dense AABB store (indexed by absolute node
	// coordinates) instead of the camera-windowed cache. Without it the full-pyramid
	// path has no tight per-node AABB and falls back to the whole level's height
	// range, which defeats terrain self-occlusion.
	aabb_dense:       u32,
}

#assert(size_of(PC_Terrain_Build) == 128)
#assert(size_of(PC_Terrain_Build) <= 128)

// Terrain_Node is one visible chunk's GPU constants. The vertex shader reads it
// by gl_InstanceIndex (the indirect command's firstInstance), derives the grid
// coordinate from gl_VertexIndex, samples the level height block, applies the
// height-only geomorph, and welds a boundary edge to a coarser neighbour's rendered
// edge. `grid.x` is the chunk step in cells, which is also the height block's sample
// stride; `morph` holds the four per-edge coarser-neighbour steps in world cells
// (-X, +X, -Z, +Z; 0 = no coarser neighbour).
Terrain_Node :: struct {
	gp:    [4]f32, // chunk world origin x, z (cells), extent x, z (cells)
	grid:  [4]f32, // step (cells), vertex cols (segments + 1), vertex rows (segments + 1), unused
	morph: [4]f32, // per-edge coarser-neighbour step (cells): -X, +X, -Z, +Z; 0 = none
	page:  [4]f32, // block base (float index), block grid x0, block grid z0, block width
	// Per-edge perpendicular context of the coarse neighbour (packed from the
	// chunk meta_x/meta_z edge words). Each component is a 16-bit edge word with
	// endpoint bytes of nibble-packed weld band / corner-chain terminal levels.
	weld:  [4]f32, // -X, +X, -Z, +Z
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
	// lod.x is the quadtree subdivide ratio the build used, published to the vertex
	// shader so its height-only geomorph completes exactly at the LOD switch.
	lod:     [4]f32,
	// lod2.x = LOD dither, lod2.y = 1 when the GPU-predicate leaf set is active
	// (the vertex shader may query its neighbour predicate), 0 for CPU builds.
	// It occupies the std430 alignment slot before splat_info.
	lod2:         [2]f32,
	// splat is the greyscale layer-id buffer. splat_info is origin.x, origin.z,
	// width, height; splat_params is span, active_layer, layer_count, unused.
	splat:        u64,
	splat_info:   [4]f32,
	splat_params: [4]f32,
	// Textured-decal list for this instance (appended so the earlier field
	// offsets stay untouched). decal_list_info.x is the entry count.
	decal_list:      u64,
	pad1:            u64,
	decal_list_info: [4]f32,
	// Per-frame lighting written before draw. lighting.xyz = resolved key-light
	// radiance (ambient-scaled), .w = 1 for procedural-sky values.
	// sky_ambient.xyz = procedural sky ambient radiance, .w = procedural flag.
	// wind_time.xy = macro wind XZ (m/s), .z = seconds, .w = wind speed.
	lighting:    [4]f32,
	sky_ambient: [4]f32,
	wind_time:   [4]f32,
	// Per-frame renderer state written once per slot before drawing. The full
	// frame context gives the terrain the same directional / Forward+ / sky
	// probe view the traditional pass uses; the shadow address feeds cascade PCSS.
	frame_global_context_buffer_addr: u64,
	shadow_cascade_buffer_addr:       u64,
	shadow_pcf_taps:                  u32,
	shadow_enabled:                   u32,
}

#assert(size_of(Terrain_Root) == 248)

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
	// 0 = fresh pyramid (tight test), 2 = stale pyramid (conservative test).
	occlusion_mode:                   u32,
	// Debug-only CullingBounds readback (see PC_Terrain_Cull.debug_addr).
	debug_addr:                       u64,
	debug_enabled:                    u32,
}

#assert(size_of(PC_Terrain_HZB) == 72)

// Terrain_Leaf_Key identifies a quadtree leaf between rebuilds so a leaf that
// survives a rebuild can reuse its AABB instead of rescanning its height samples,
// and so the outer view ring can tell whether a just-beyond-cutoff node was a leaf
// last build. Bounds depend only on (level, ix, iz) and the height revision.
@(private)
Terrain_Leaf_Key :: struct {
	ix:    i32,
	iz:    i32,
	level: i32,
	min_y: f32,
	max_y: f32,
}

// Terrain_Block_Rect is a half-open [x0,x1) x [y0,y1) range of *physical* block
// samples written by one rebuild. The per-level height store is a ring: a world
// sample maps to physical index (local + ring) mod width, so advancing the window
// writes only the newly exposed rows/columns and leaves the overlap in place.
Terrain_Block_Rect :: struct {
	x0, y0, x1, y1: i32,
}

// Terrain_Block_Dirty is the physical region one rebuild wrote. `full` means the
// whole block changed (first build / structure change), so uploaders must copy all
// of it. Otherwise `rects[:count]` lists the written strips (a wrapped range
// splits into at most two rects per axis).
Terrain_Block_Dirty :: struct {
	rects: [4]Terrain_Block_Rect,
	count: u32,
	full:  bool,
}

// Terrain_Clip_State is the CPU-side world-anchored quadtree for the active
// terrain: one height block per level and one cull chunk per visible leaf,
// rebuilt when the camera crosses a cell, the view distance changes or the
// authored heights change. The surface is world-fixed, so it never needs a
// per-frame rebuild. `blocks`, `chunks` and `indices` are uploaded to the frame
// slot's GPU buffers by terrain_mesh_upload_slot.
Terrain_Clip_State :: struct {
	valid:            bool,
	center_cell:      [2]i32, // finest-snapped camera cell (rebuild gate + block centre)
	build_revision:   u64,
	build_generation: u64,
	build_view_distance: f32,
	build_lod_subdivide: f32,
	blocks:           []f32,
	// aabb is the per-level AABB cache TerrainBuild.comp reads instead of scanning
	// heights every frame. Layout matches TERRAIN_AABB_LEVEL_FLOATS above; it is
	// rebuilt only when the level block is rebuilt (height revision or recentre).
	aabb:             []f32,
	chunks:           []Terrain_Cull_Chunk,
	// chunks_alt is the scratch buffer the LOD-balance pass writes the next
	// restricted-quadtree leaf set into; the two slices are swapped per pass.
	chunks_alt:       []Terrain_Cull_Chunk,
	chunk_count:      u32,
	// level_count is the number of height blocks built (one per LOD up to the
	// world's coarsest level); the block upload needs the level count.
	level_count:      u32,
	// Per-level camera-windowed block centre (cells) and the generation bumped when
	// that block is rebuilt. The centre only affects which sample indices a chunk
	// reads, never its world positions, so recentring cannot move the surface.
	level_center:     [TERRAIN_CLIP_LEVELS][2]i32,
	level_generation: [TERRAIN_CLIP_LEVELS]u64,
	// Per-level physical ring offset and the strips this build wrote. The ring lets
	// a camera-cell crossing update only the newly exposed rows/columns instead of
	// re-uploading the whole block; the shader indexes with `(local + ring) % width`.
	level_ring_x:     [TERRAIN_CLIP_LEVELS]i32,
	level_ring_z:     [TERRAIN_CLIP_LEVELS]i32,
	level_dirty:      [TERRAIN_CLIP_LEVELS]Terrain_Block_Dirty,
	// Previous build's leaf set, for AABB reuse and the outer view-ring survival
	// check. `leaf_slots` is an open-addressing index into it (value = key index + 1,
	// 0 = empty) so a leaf lookup is O(1) rather than O(leaf count).
	leaf_keys:        []Terrain_Leaf_Key,
	leaf_slots:       []u32,
	leaf_key_count:   u32,
	// uniform is set when the authored world fits as a static full-resolution
	// block grid: every chunk is step 1 at a fixed world position and the build does
	// not depend on the camera at all, so the surface cannot move under WASD.
	uniform:          bool,
	uniform_samples:  u32,
	indices:          []u32,
	index_count:      u32,
	// GPU-driven build. When `gpu_build` is set the CPU only fills the per-level
	// height pyramid (uploaded once per revision); TerrainBuild.comp selects the leaf
	// set from the camera every frame, so there is no CPU traversal, no per-crossing
	// upload and no hysteresis/balance. `gpu_offset`/`gpu_width` are the pyramid layout
	// (float base and grid width per level); `gpu_generation` gates the pyramid upload.
	gpu_build:      bool,
	// gpu_windowed selects the camera-windowed per-level blocks (arbitrary world
	// size) instead of the full pyramid. gpu_block_x0/z0 are the world-cell origin of
	// each level's window; with gpu_width/offset they feed TerrainBuild.comp's block
	// sample base and the chunk `page` the vertex shader already reads.
	gpu_windowed:  bool,
	gpu_levels:     u32,
	gpu_max_level:  u32,
	gpu_samples:    u32,
	gpu_offset:     [TERRAIN_CLIP_LEVELS]u32,
	gpu_width:      [TERRAIN_CLIP_LEVELS]u32,
	gpu_block_x0:   [TERRAIN_CLIP_LEVELS]i32,
	gpu_block_z0:   [TERRAIN_CLIP_LEVELS]i32,
	gpu_generation: u64,
}

// Terrain_Clip_Request is the immutable input of one clipmap build. It is
// snapshotted under the state lock and handed to the background worker, which
// only reads it (never `Terrain_Mesh_State`), so a build cannot race a publish.
// `prev` is the published clip at snapshot time: the build reuses its leaf index
// for cached AABBs and rolls its height blocks. Its arrays stay alive because a
// republish joins the worker before freeing them.
@(private)
Terrain_Clip_Request :: struct {
	heights:       []f32,
	// source is the tiled page pool when the instance was published from a
	// Terrain_Source_Desc; it supersedes `heights` for block fills.
	source:        ^Terrain_Source,
	cells:         int,
	cell_size:     f32,
	origin:        [3]f32,
	revision:      u64,
	eye_x:         f32,
	eye_z:         f32,
	view_distance: f32,
	generation:    u64,
	prev:          Terrain_Clip_State,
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
	// world cell. Empty when the instance is published from a tiled source.
	heights:         []f32,
	// source_enabled selects the tiled page pool instead of `heights`; the
	// build request points at `build_source`, which resolves through `source_pool`.
	source_enabled:  bool,
	source_pool:     Terrain_Source_Pool,
	build_source:    Terrain_Source,
	// source_lock guards source_pool between the background clipmap worker and
	// the frame-thread weather height window sampler. state.lock still guards
	// publishing/tearing down the pool itself.
	source_lock:     sync.Mutex,
	// clip_generation is a process-monotonic build counter. terrain_mesh_set and
	// clear reset `clip` but not this, so the GPU slot's uploaded-generation gate
	// can never coincide with a fresh clipmap built from a reallocated buffer.
	clip_generation: u64,
	// clip is the published clip: what uploads and stats read. clip_build is the
	// background worker's private target; on completion the frame thread swaps the
	// two whole structs. The arrays are disjoint, so a build never writes what an
	// upload reads and the swap needs no copy.
	clip:            Terrain_Clip_State,
	clip_build:      Terrain_Clip_State,
	// Background build handshake. The frame thread writes `build_request` and
	// raises `build_requested`; the worker clears it, builds, then raises
	// `build_done`; the frame thread consumes and swaps. `build_in_flight` spans
	// request -> consume, so a second request never overwrites a pending one.
	build_thread:    ^thread.Thread,
	build_stop:      b32,
	build_in_flight: b32,
	build_requested: b32,
	build_done:      b32,
	build_request:   Terrain_Clip_Request,
	// Per-level dirty history so each frame slot can catch up from the last build it
	// uploaded to the current one by copying only the intervening strips. The history
	// is frame-thread owned (written under `lock` on publish, read under `lock` on
	// upload); the worker never touches it.
	dirty_count:     [TERRAIN_CLIP_LEVELS]u64,
	dirty_last_gen:  [TERRAIN_CLIP_LEVELS]u64,
	dirty_history:   [TERRAIN_CLIP_LEVELS][TERRAIN_DIRTY_HISTORY]Terrain_Block_Dirty,
	// last_build_ns is the wall time of the most recent clipmap build (inline or
	// worker). Read only by the env-gated terrain probe.
	last_build_ns:   i64,
}

@(private)
TERRAIN_MESHES: [TERRAIN_MAX_INSTANCES]Terrain_Mesh_State

// Per frame-slot cursor into each level's dirty history. A slot is reused every
// MAX_FRAMES_IN_FLIGHT frames, so it catches up by copying only the strips written
// since its cursor; if it fell further behind than the history it uploads the whole
// block. Frame-thread only.
@(private)
TERRAIN_SLOT_DIRTY_SEQ: [MAX_FRAMES_IN_FLIGHT][TERRAIN_MAX_INSTANCES][TERRAIN_CLIP_LEVELS]u64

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

// Set per frame by the upload step. True when the shade pass may compact the
// terrain candidates against the Hi-Z pyramid: occlusion on, a matched-viewpoint
// pyramid is initialized, the camera is usable, and terrain-as-occludee is enabled.
// The compaction site picks the tight (fresh prepass) or conservative (end-of-frame)
// test from whether a prepass pyramid is available.
@(private)
TERRAIN_HZB_ALLOWED: bool

@(private)
TERRAIN_HZB_ENV_READ: bool
@(private)
TERRAIN_HZB_ENV: bool

// terrain_hzb_env_enabled resolves the terrain-as-occludee switch. It is ON by
// default (the heightfield self-occludes and occludes map geometry behind it);
// BF_GPU_TERRAIN_HZB=0 disables it for A/B measurement. The gate below still
// requires a matched-viewpoint, initialized pyramid, so this cannot false-reject
// against a camera cut.
@(private)
terrain_hzb_env_enabled :: proc() -> bool {
	if !TERRAIN_HZB_ENV_READ {
		TERRAIN_HZB_ENV_READ = true
		value := os.get_env_alloc("BF_GPU_TERRAIN_HZB", context.temp_allocator)
		TERRAIN_HZB_ENV = !(value == "0" || value == "off" || value == "false")
	}
	return TERRAIN_HZB_ENV
}

// terrain_hzb_gate resolves whether terrain-as-occludee culling may run this
// frame. It accepts either pyramid: the fresh depth-prepass pyramid (tight test)
// or the end-of-frame pyramid from a matched viewpoint (conservative test, chosen
// at the compaction site). Both are predicate-safe because the matched-viewpoint
// validity is required here and the conservative test keeps border/sub-pixel and
// near-coplanar boxes.
terrain_hzb_gate :: proc(
	occlusion_enabled, camera_valid, env_enabled, terrain_active: bool,
	cpu_visibility, hiz_initialized, camera_present: bool,
) -> bool {
	if !occlusion_enabled || !camera_valid || !env_enabled || !terrain_active do return false
	if cpu_visibility || !hiz_initialized || !camera_present do return false
	return true
}

// terrain_async_build_enabled defaults to on; BF_GPU_TERRAIN_ASYNC_BUILD=0 forces
// the synchronous clipmap rebuild, for A/B measurement of the camera-motion hitch.
@(private)
TERRAIN_ASYNC_BUILD_ENV_READ: bool
@(private)
TERRAIN_ASYNC_BUILD_ENV: bool

@(private)
terrain_async_build_enabled :: proc() -> bool {
	if !TERRAIN_ASYNC_BUILD_ENV_READ {
		TERRAIN_ASYNC_BUILD_ENV_READ = true
		TERRAIN_ASYNC_BUILD_ENV = os.get_env_alloc("BF_GPU_TERRAIN_ASYNC_BUILD", context.temp_allocator) != "0"
	}
	return TERRAIN_ASYNC_BUILD_ENV
}

// terrain_sweep_enabled is BF_GPU_TERRAIN_SWEEP=1: pan the active camera along +X
// each frame so a delayed headless capture exercises LOD cell crossings (the bench
// orbit only runs in the game build). Pure translation keeps the view rotation fixed,
// so the view/view_proj update is exact and needs no look-at.
@(private)
TERRAIN_SWEEP_ENV_READ: bool
@(private)
TERRAIN_SWEEP_ENV: bool

@(private)
terrain_sweep_enabled :: proc() -> bool {
	if !TERRAIN_SWEEP_ENV_READ {
		TERRAIN_SWEEP_ENV_READ = true
		value := os.get_env("BF_GPU_TERRAIN_SWEEP", context.allocator)
		defer delete(value)
		TERRAIN_SWEEP_ENV = value == "1" || value == "on" || value == "true"
	}
	return TERRAIN_SWEEP_ENV
}

@(private)
TERRAIN_SWEEP_T: f32

@(private)
terrain_sweep_camera :: proc(gpu: ^GPU_Scene) {
	ci := int(gpu.frame_active_camera)
	if ci < 0 || ci >= len(gpu.cameras.data) do return
	// GPU camera data is rebuilt from the (static) scene camera every frame, so apply a
	// deterministic growing offset from that pristine pose rather than accumulating on
	// the overwritten copy.
	TERRAIN_SWEEP_T = min(TERRAIN_SWEEP_T + 2.0, 300.0)
	t := TERRAIN_SWEEP_T
	cam := &gpu.cameras.data[ci]
	v := cam.view
	// t_new = t - R*d for a world-space camera translation d = (t, 0, 0).
	v[12] -= v[0] * t
	v[13] -= v[1] * t
	v[14] -= v[2] * t
	cam.view = v
	cam.eye = mth.Vec4{cam.eye.x + t, cam.eye.y, cam.eye.z, 1}
	cam.view_proj_vulkan = mat4_mul(cam.proj_vulkan, v)
}

// terrain_test_scaffold is BF_GPU_TERRAIN_TEST_CELLS=<n>: publish a procedural height
// field of n cells as instance 0 for a few frames, so a large terrain can be exercised
// without authoring a map. The editor's terrain sync is signature-gated, so after these
// frames it does not fight the scaffold.
@(private)
TERRAIN_TEST_CELLS_ENV_READ: bool
@(private)
TERRAIN_TEST_CELLS: int
@(private)
TERRAIN_TEST_FRAMES: u32

@(private)
terrain_test_cells :: proc() -> int {
	if !TERRAIN_TEST_CELLS_ENV_READ {
		TERRAIN_TEST_CELLS_ENV_READ = true
		value := os.get_env("BF_GPU_TERRAIN_TEST_CELLS", context.allocator)
		defer delete(value)
		if n, ok := strconv.parse_int(value); ok && n > 0 do TERRAIN_TEST_CELLS = n
	}
	return TERRAIN_TEST_CELLS
}

@(private)
terrain_test_height :: proc(x, z: int) -> f32 {
	fx := f64(x)
	fz := f64(z)
	h := 40.0 * math.sin(fx*0.0121) * math.cos(fz*0.0098)
	h += 14.0 * math.sin((fx+fz)*0.031)
	h += 5.0 * math.sin(fx*0.19) * math.cos(fz*0.23)
	return f32(h)
}

// BF_GPU_TERRAIN_TEST_SOURCE=1 publishes the scaffold as a tiled source instead
// of a full RAM field, so a >TERRAIN_GPU_BUILD_MAX_CELLS world builds without
// allocating the whole grid. It exercises the same page pool the .bmap reader
// feeds.
@(private)
TERRAIN_TEST_SOURCE_ENV_READ: bool
@(private)
TERRAIN_TEST_SOURCE_ENV: bool

@(private)
terrain_test_source_enabled :: proc() -> bool {
	if !TERRAIN_TEST_SOURCE_ENV_READ {
		TERRAIN_TEST_SOURCE_ENV_READ = true
		value := os.get_env("BF_GPU_TERRAIN_TEST_SOURCE", context.allocator)
		defer delete(value)
		TERRAIN_TEST_SOURCE_ENV = value == "1" || value == "on" || value == "true"
	}
	return TERRAIN_TEST_SOURCE_ENV
}

@(private)
Terrain_Test_Source :: struct {
	cells:     int,
	mip_count: u32,
	mips:      [Core.TERRAIN_SOURCE_MAX_MIPS]Core.Terrain_Source_Mip,
}

@(private)
TERRAIN_TEST_SOURCE_STATE: Terrain_Test_Source

@(private)
terrain_test_read_tile :: proc(user: rawptr, mip, tile: u32, out: [^]f32) -> bool {
	src := cast(^Terrain_Test_Source)user
	m := src.mips[mip]
	t := int(m.tile_cells)
	axis := t + int(m.overlap)
	step := int(m.step)
	tiles_x := int(m.tiles_x)
	tx := int(tile) % tiles_x
	tz := int(tile) / tiles_x
	tile_span := t * step
	for lz in 0 ..< axis {
		wz := min(tz * tile_span + lz * step, src.cells)
		for lx in 0 ..< axis {
			wx := min(tx * tile_span + lx * step, src.cells)
			out[lz * axis + lx] = terrain_test_height(wx, wz)
		}
	}
	return true
}

@(private)
terrain_test_publish :: proc(cells: int) -> bool {
	// Reuse the current instance 0 origin so the editor's framed camera (on the map
	// region) still sees the larger procedural terrain.
	origin: [3]f32
	{
		state := &TERRAIN_MESHES[0]
		sync.mutex_lock(&state.lock)
		if int(state.cells) > 0 do origin = state.origin
		sync.mutex_unlock(&state.lock)
	}

	if terrain_test_source_enabled() {
		// Mirror a real .bmap: one mip per power-of-two step so a coarse level
		// block pages a handful of tiles instead of the whole 1 m grid.
		tile_cells := 256
		TERRAIN_TEST_SOURCE_STATE = Terrain_Test_Source{cells = cells}
		mi := 0
		step := u32(1)
		for step <= u32(cells) && mi < Core.TERRAIN_SOURCE_MAX_MIPS {
			span := tile_cells * int(step)
			tiles := max((cells + span - 1) / span, 1)
			TERRAIN_TEST_SOURCE_STATE.mips[mi] = Core.Terrain_Source_Mip {
				step       = step,
				tile_cells = u32(tile_cells),
				tiles_x    = u32(tiles),
				tiles_z    = u32(tiles),
				overlap    = 1,
				format     = .F32,
				tile_count = u32(tiles * tiles),
			}
			mi += 1
			if step > u32(cells) / 2 do break
			step *= 2
		}
		TERRAIN_TEST_SOURCE_STATE.mip_count = u32(mi)
		src := Core.Terrain_Source_Desc {
			version   = 1,
			cells     = u32(cells),
			cell_size = 1.0,
			origin    = origin,
			mip_count = u32(mi),
			read_tile = terrain_test_read_tile,
			user      = rawptr(&TERRAIN_TEST_SOURCE_STATE),
		}
		for i in 0 ..< mi do src.mips[i] = TERRAIN_TEST_SOURCE_STATE.mips[i]
		desc := Core.Terrain_Mesh_Desc {
			cell_size = 1.0,
			origin    = origin,
			source    = &src,
		}
		return terrain_mesh_set(&desc)
	}

	width := cells + 1
	heights := make([]f32, width * width, context.allocator)
	defer delete(heights, context.allocator)
	for z in 0 ..< width {
		row := z * width
		for x in 0 ..< width do heights[row + x] = terrain_test_height(x, z)
	}
	desc := Core.Terrain_Mesh_Desc {
		heights      = raw_data(heights),
		height_width = u32(width),
		cell_size    = 1.0,
		origin       = origin,
	}
	return terrain_mesh_set(&desc)
}

@(private)
terrain_test_scaffold :: proc() {
	target := terrain_test_cells()
	if target <= 0 || TERRAIN_TEST_FRAMES > 8 do return
	TERRAIN_TEST_FRAMES += 1
	state := &TERRAIN_MESHES[0]
	sync.mutex_lock(&state.lock)
	active := int(state.cells) == target && (len(state.heights) > 0 || state.source_enabled)
	sync.mutex_unlock(&state.lock)
	if active do return
	_ = terrain_test_publish(target)
}

// terrain_probe_enabled is BF_GPU_TERRAIN_PROBE=1: log one line per active instance
// when the published clip changes (chunk count, build ms, upload ms), and shout when a
// build publishes zero chunks while the terrain is active. That distinguishes a
// data/cull hole (count drops or upload was skipped) from a raster seam (count is
// stable and only pixels are missing) on the exact frame.
@(private)
TERRAIN_PROBE_ENV_READ: bool
@(private)
TERRAIN_PROBE_ENV: bool
@(private)
TERRAIN_PROBE_LAST_CHUNKS: [TERRAIN_MAX_INSTANCES]u32

@(private)
TERRAIN_PROBE_ONCE: bool

@(private)
TERRAIN_CULL_PROBE_ONCE: bool

@(private)
TERRAIN_HZB_PROBE_ONCE: bool

@(private)
terrain_probe_enabled :: proc() -> bool {
	if !TERRAIN_PROBE_ENV_READ {
		TERRAIN_PROBE_ENV_READ = true
		// os.get_env (heap) rather than get_env_alloc(temp): the frame DAG
		// thread's temp allocator is not reliable.
		value := os.get_env("BF_GPU_TERRAIN_PROBE", context.allocator)
		defer delete(value)
		TERRAIN_PROBE_ENV = value == "1" || value == "on" || value == "true"
	}
	return TERRAIN_PROBE_ENV
}

// terrain_mesh_set_at copies one authored height field into renderer instance
// `index`. The clipmap samples it by world cell each frame; topology is generated
// by the renderer, so the authoring-side index and chunk lists are not consumed.
// Instance 0 is the active region and owns the shared micro-decal layer.
terrain_mesh_set_at :: proc(index: int, desc: ^Core.Terrain_Mesh_Desc) -> bool {
	state := terrain_mesh_state_at(index)
	if state == nil || desc == nil do return false
	using_source := desc.source != nil
	cell_size := using_source ? desc.source.cell_size : desc.cell_size
	origin := using_source ? desc.source.origin : desc.origin
	if !(cell_size > 0) {
		log.warn("[BF_GPU] terrain rejected: non-positive cell size")
		return false
	}
	height_samples := 0
	if using_source {
		if desc.source.read_tile == nil || desc.source.mip_count == 0 || desc.source.cells == 0 {
			log.warn("[BF_GPU] terrain rejected: incomplete tiled source")
			return false
		}
	} else {
		height_samples = int(desc.height_width) * int(desc.height_width)
		if height_samples <= 0 || desc.heights == nil do return false
	}

	allocator := state.allocator
	if allocator.procedure == nil do allocator = context.allocator

	sync.mutex_lock(&state.lock)
	// A background build may be reading the current arrays. Join it before this
	// publish replaces (and frees) them.
	terrain_clip_stop_worker_locked(state)

	// Build a fresh pool before touching the published state so a failure leaves
	// the current terrain intact.
	new_pool: Terrain_Source_Pool
	if using_source {
		if !terrain_source_pool_init(&new_pool, desc.source, allocator) {
			log.warn("[BF_GPU] terrain rejected: source page pool init failed")
			sync.mutex_unlock(&state.lock)
			return false
		}
	}

	heights: []f32
	if !using_source {
		heights = make([]f32, height_samples, allocator)
		copy(heights, desc.heights[:height_samples])
	}
	// Two independent clip buffers: the published one and the worker's target. The
	// topology is identical, so allocate the shared index template twice rather
	// than share one slice across the swap.
	indices, index_count := terrain_clip_build_indices(allocator)
	indices_b, index_count_b := terrain_clip_build_indices(allocator)
	if indices == nil || indices_b == nil {
		if heights != nil do delete(heights, allocator)
		if indices != nil do delete(indices, allocator)
		if indices_b != nil do delete(indices_b, allocator)
		terrain_source_pool_destroy(&new_pool)
		sync.mutex_unlock(&state.lock)
		return false
	}
	blocks_samples := int(TERRAIN_CLIP_SAMPLES) * int(TERRAIN_CLIP_LEVELS)
	pyramid_cells := using_source ? int(desc.source.cells) : int(desc.height_width) - 1
	if !using_source && terrain_gpu_build_enabled() && pyramid_cells > int(TERRAIN_UNIFORM_MAX_CELLS) &&
		pyramid_cells <= int(TERRAIN_GPU_BUILD_MAX_CELLS) {
		if ps := terrain_pyramid_samples(pyramid_cells); ps > 0 && ps <= int(TERRAIN_PYRAMID_SAMPLES_MAX) {
			blocks_samples = max(blocks_samples, ps)
		}
	}
	blocks := make([]f32, blocks_samples, allocator)
	// The windowed cache and the full-pyramid dense store share one CPU slice; the GPU
	// sees them contiguously after the height store (TERRAIN_AABB_BASE layout).
	aabb_samples := int(TERRAIN_AABB_TOTAL_FLOATS + TERRAIN_AABB_DENSE_TOTAL_FLOATS)
	aabb := make([]f32, aabb_samples, allocator)
	aabb_b := make([]f32, aabb_samples, allocator)
	terrain_aabb_sentinel_fill(aabb)
	terrain_aabb_sentinel_fill(aabb_b)
	chunks := make([]Terrain_Cull_Chunk, TERRAIN_CHUNK_CAP, allocator)
	chunks_alt := make([]Terrain_Cull_Chunk, TERRAIN_CHUNK_CAP, allocator)
	leaf_keys := make([]Terrain_Leaf_Key, TERRAIN_CHUNK_CAP, allocator)
	leaf_slots := make([]u32, TERRAIN_LEAF_SLOTS, allocator)
	blocks_b := make([]f32, blocks_samples, allocator)
	chunks_b := make([]Terrain_Cull_Chunk, TERRAIN_CHUNK_CAP, allocator)
	chunks_alt_b := make([]Terrain_Cull_Chunk, TERRAIN_CHUNK_CAP, allocator)
	leaf_keys_b := make([]Terrain_Leaf_Key, TERRAIN_CHUNK_CAP, allocator)
	leaf_slots_b := make([]u32, TERRAIN_LEAF_SLOTS, allocator)

	delete(state.heights, state.allocator)
	terrain_source_pool_destroy(&state.source_pool)
	delete(state.clip.indices, state.allocator)
	delete(state.clip.blocks, state.allocator)
	delete(state.clip.chunks, state.allocator)
	delete(state.clip.chunks_alt, state.allocator)
	delete(state.clip.leaf_keys, state.allocator)
	delete(state.clip.leaf_slots, state.allocator)
	delete(state.clip_build.indices, state.allocator)
	delete(state.clip_build.blocks, state.allocator)
	delete(state.clip_build.chunks, state.allocator)
	delete(state.clip_build.chunks_alt, state.allocator)
	delete(state.clip_build.leaf_keys, state.allocator)
	delete(state.clip_build.leaf_slots, state.allocator)
	delete(state.clip.aabb, state.allocator)
	delete(state.clip_build.aabb, state.allocator)
	state.allocator = allocator
	state.heights = heights
	state.source_enabled = using_source
	if using_source {
		state.source_pool = new_pool
		state.cells = desc.source.cells
		state.height_width = desc.source.cells + 1
	} else {
		state.cells = desc.height_width - 1
		state.height_width = desc.height_width
	}
	state.cell_size = cell_size
	state.origin = origin
	state.build_source = Terrain_Source {
		heights = state.heights,
		cells   = int(state.cells),
		pool    = using_source ? &state.source_pool : nil,
	}
	// A fresh publish invalidates every slot's dirty cursor; the first build's full
	// dirty records will re-upload the whole store to each slot as it comes up.
	state.dirty_count = {}
	state.dirty_last_gen = {}
	state.dirty_history = {}
	for slot in 0 ..< MAX_FRAMES_IN_FLIGHT do TERRAIN_SLOT_DIRTY_SEQ[slot][index] = {}
	state.clip = Terrain_Clip_State {
		blocks         = blocks,
		aabb           = aabb,
		chunks         = chunks,
		chunks_alt     = chunks_alt,
		leaf_keys      = leaf_keys,
		leaf_slots     = leaf_slots,
		indices        = indices,
		index_count    = index_count,
		build_revision = ~u64(0),
	}
	state.clip_build = Terrain_Clip_State {
		blocks         = blocks_b,
		aabb           = aabb_b,
		chunks         = chunks_b,
		chunks_alt     = chunks_alt_b,
		leaf_keys      = leaf_keys_b,
		leaf_slots     = leaf_slots_b,
		indices        = indices_b,
		index_count    = index_count_b,
		build_revision = ~u64(0),
	}
	state.revision += 1
	cells := state.cells
	sync.mutex_unlock(&state.lock)

	if cells > 0 {
		span := f32(cells) * cell_size
		res := u32(clamp(int(cells) * 2, int(TERRAIN_DECAL_MIN_RES), int(TERRAIN_DECAL_MAX_RES)))
		_ = terrain_decals_configure_at(index, origin.x, origin.z, span, res)
	}
	return true
}

// terrain_mesh_set publishes instance 0 (the active region).
terrain_mesh_set :: proc(desc: ^Core.Terrain_Mesh_Desc) -> bool {
	return terrain_mesh_set_at(0, desc)
}

// terrain_mesh_height_source_info reports the active instance's flat whole-world
// height source for GPU consumers that need a world-XZ ground reference. Tiled
// sources have no flat array and return ok = false.
terrain_mesh_height_source_info :: proc(index: int) -> (
	samples: int,
	cells: u32,
	cell_size: f32,
	origin: [3]f32,
	revision: u64,
	ok: bool,
) {
	state := terrain_mesh_state_at(index)
	if state == nil do return
	sync.mutex_lock(&state.lock)
	defer sync.mutex_unlock(&state.lock)
	if state.source_enabled || len(state.heights) == 0 || state.cells == 0 || !(state.cell_size > 0) {
		return
	}
	return len(state.heights), state.cells, state.cell_size, state.origin, state.revision, true
}

// terrain_mesh_height_source_copy copies the flat whole-world height source into
// dst under the state lock. It fails when the source is tiled or dst is short.
terrain_mesh_height_source_copy :: proc(index: int, dst: []f32) -> (revision: u64, ok: bool) {
	state := terrain_mesh_state_at(index)
	if state == nil || len(dst) == 0 do return
	sync.mutex_lock(&state.lock)
	defer sync.mutex_unlock(&state.lock)
	if state.source_enabled || len(state.heights) == 0 || len(dst) < len(state.heights) do return
	copy(dst, state.heights)
	return state.revision, true
}

// terrain_mesh_height_source_tiled_info reports the active instance's tiled
// height source metadata for GPU consumers that sample a local ground window.
terrain_mesh_height_source_tiled_info :: proc(index: int) -> (
	cells: u32,
	cell_size: f32,
	origin: [3]f32,
	revision: u64,
	ok: bool,
) {
	state := terrain_mesh_state_at(index)
	if state == nil do return
	sync.mutex_lock(&state.lock)
	defer sync.mutex_unlock(&state.lock)
	if !state.source_enabled || !state.source_pool.enabled || state.cells == 0 || !(state.cell_size > 0) {
		return
	}
	return state.cells, state.cell_size, state.origin, state.revision, true
}

// terrain_mesh_height_source_window_copy samples a (window_cells+1)^2 bilinearly
// interpolated height window from the active tiled source. It fails for flat
// sources (use terrain_mesh_height_source_copy) and short buffers.
terrain_mesh_height_source_window_copy :: proc(
	index: int,
	window_origin_x, window_origin_z, window_cell_size: f32,
	window_cells: u32,
	dst: []f32,
) -> (revision: u64, ok: bool) {
	state := terrain_mesh_state_at(index)
	if state == nil || window_cells == 0 || !(window_cell_size > 0) do return
	width := int(window_cells) + 1
	if len(dst) < width * width do return
	sync.mutex_lock(&state.lock)
	defer sync.mutex_unlock(&state.lock)
	if !state.source_enabled || !state.source_pool.enabled do return
	// Never stall the render thread on a background clipmap build: keep the
	// previous window and retry next frame while the worker holds the pool.
	if !sync.mutex_try_lock(&state.source_lock) do return
	defer sync.mutex_unlock(&state.source_lock)
	mi := terrain_source_mip_for_step(&state.source_pool, 1)
	if mi < 0 do return
	m := state.source_pool.desc.mips[mi]
	for z in 0 ..< width {
		wz := window_origin_z + f32(z) * window_cell_size
		for x in 0 ..< width {
			wx := window_origin_x + f32(x) * window_cell_size
			dst[z * width + x] = terrain_source_pool_sample_bilinear_mip(
				&state.source_pool, u32(mi), m, wx, wz, state.origin, state.cell_size,
			)
		}
	}
	return state.revision, true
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

// terrain_mesh_shadow_revision fingerprints the terrain geometry and visual
// revision inputs so the static shadow cache invalidates on sculpt edits or
// decal/splat updates.
terrain_mesh_shadow_revision :: proc() -> u64 {
	h := fnv1a_init()
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		state := &TERRAIN_MESHES[i]
		sync.mutex_lock(&state.lock)
		vals := [3]u64{state.clip_generation, state.clip.build_generation, state.clip.gpu_generation}
		sync.mutex_unlock(&state.lock)
		for v in vals do h = (h ~ v) * 1099511628211
	}
	sync.mutex_lock(&TERRAIN_DECALS.lock)
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		layer := &TERRAIN_DECALS.layers[i]
		h = (h ~ layer.revision) * 1099511628211
		h = (h ~ layer.list_revision) * 1099511628211
	}
	sync.mutex_unlock(&TERRAIN_DECALS.lock)
	sync.mutex_lock(&TERRAIN_SPLAT.lock)
	h = (h ~ TERRAIN_SPLAT.revision) * 1099511628211
	sync.mutex_unlock(&TERRAIN_SPLAT.lock)
	return h
}

terrain_mesh_clear_at :: proc(index: int) {
	state := terrain_mesh_state_at(index)
	if state == nil do return
	sync.mutex_lock(&state.lock)
	terrain_clip_stop_worker_locked(state)
	delete(state.heights, state.allocator)
	terrain_source_pool_destroy(&state.source_pool)
	delete(state.clip.indices, state.allocator)
	delete(state.clip.blocks, state.allocator)
	delete(state.clip.chunks, state.allocator)
	delete(state.clip.chunks_alt, state.allocator)
	delete(state.clip.leaf_keys, state.allocator)
	delete(state.clip.leaf_slots, state.allocator)
	delete(state.clip_build.indices, state.allocator)
	delete(state.clip_build.blocks, state.allocator)
	delete(state.clip_build.chunks, state.allocator)
	delete(state.clip_build.chunks_alt, state.allocator)
	delete(state.clip_build.leaf_keys, state.allocator)
	delete(state.clip_build.leaf_slots, state.allocator)
	delete(state.clip.aabb, state.allocator)
	delete(state.clip_build.aabb, state.allocator)
	state.heights = nil
	state.source_enabled = false
	state.build_source = {}
	state.dirty_count = {}
	state.dirty_last_gen = {}
	state.dirty_history = {}
	for slot in 0 ..< MAX_FRAMES_IN_FLIGHT do TERRAIN_SLOT_DIRTY_SEQ[slot][index] = {}
	state.clip = {}
	state.clip_build = {}
	state.cells = 0
	state.height_width = 0
	state.allocator = {}
	state.revision += 1
	sync.mutex_unlock(&state.lock)
	terrain_decals_clear_at(index)
}

// terrain_mesh_stop_background_builds joins every instance's clipmap worker. Must
// run before the module (and therefore the worker's code) is unloaded; republish
// and clear call the per-instance form under the state lock.
terrain_mesh_stop_background_builds :: proc() {
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		state := &TERRAIN_MESHES[i]
		sync.mutex_lock(&state.lock)
		terrain_clip_stop_worker_locked(state)
		sync.mutex_unlock(&state.lock)
	}
}

terrain_mesh_clear :: proc() {
	for i in 0 ..< TERRAIN_MAX_INSTANCES do terrain_mesh_clear_at(i)
}

@(private)
terrain_mesh_active_at :: proc(index: int) -> bool {
	state := terrain_mesh_state_at(index)
	if state == nil do return false
	sync.mutex_lock(&state.lock)
	active := state.cells > 0 && (len(state.heights) > 0 || state.source_enabled)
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


// terrain_clip_build_indices builds the shared chunk topologies largest-first:
// TERRAIN_CHUNK_QUADS, /2, /4 ... down to a single quad. A render chunk indexes
// the section matching its `segments` (see terrain_chunk_topology_first_index);
// the full 32x32 grid stays at offset 0 with index_count as its count.
@(private)
terrain_clip_build_indices :: proc(allocator: mem.Allocator) -> (indices: []u32, index_count: u32) {
	q := int(TERRAIN_CHUNK_QUADS)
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
	for seg := q; seg >= 1; seg >>= 1 {
		cols := seg + 1
		for j in 0 ..< seg {
			for i in 0 ..< seg do emit(indices, &n, cols, i, j)
		}
	}
	return indices[:n], u32(q * q * 6)
}

// ---------------------------------------------------------------------------
//* Tiled source page pool

// A bounded cache of decoded source tiles. A block fill reads a source tile
// through it; a miss streams the tile with the source's read callback (the
// .bmap reader) and evicts the least-recently-used page. This keeps runtime
// source RAM O(page cap) instead of O(world).
TERRAIN_SOURCE_PAGE_CAP      :: 48
TERRAIN_SOURCE_TILE_MAX_CELLS :: 4096
TERRAIN_SOURCE_TILES_MAX      :: 1 << 20

@(private)
Terrain_Source_Page :: struct {
	mip:       u32,
	tile:      u32,
	last_used: u64,
	valid:     bool,
	samples:   []f32,
}

@(private)
Terrain_Source_Pool :: struct {
	enabled:          bool,
	desc:             Core.Terrain_Source_Desc,
	samples_per_page: int,
	pages:            [TERRAIN_SOURCE_PAGE_CAP]Terrain_Source_Page,
	table:            map[[2]u32]int,
	clock:            u64,
	allocator:        mem.Allocator,
}

// Terrain_Source is the sample resolver a level block fill reads. `pool` is nil
// for the authored full-field source (the exact oracle) and set for tiled
// paging.
@(private)
Terrain_Source :: struct {
	heights: []f32,
	cells:   int,
	pool:    ^Terrain_Source_Pool,
}

@(private)
terrain_source_pool_destroy :: proc(pool: ^Terrain_Source_Pool) {
	if pool == nil do return
	for i in 0 ..< TERRAIN_SOURCE_PAGE_CAP {
		if pool.pages[i].samples != nil do delete(pool.pages[i].samples, pool.allocator)
	}
	if pool.table != nil do delete(pool.table)
	pool^ = {}
}

@(private)
terrain_source_pool_init :: proc(
	pool: ^Terrain_Source_Pool,
	desc: ^Core.Terrain_Source_Desc,
	allocator: mem.Allocator,
) -> bool {
	if pool == nil || desc == nil || desc.read_tile == nil do return false
	if desc.cells == 0 || desc.mip_count == 0 do return false
	if int(desc.mip_count) > int(Core.TERRAIN_SOURCE_MAX_MIPS) do return false
	axis_max := 0
	for i in 0 ..< int(desc.mip_count) {
		m := desc.mips[i]
		if m.tile_cells == 0 || m.tile_cells > TERRAIN_SOURCE_TILE_MAX_CELLS do return false
		if m.tiles_x == 0 || m.tiles_z == 0 do return false
		if u64(m.tiles_x) * u64(m.tiles_z) > u64(TERRAIN_SOURCE_TILES_MAX) do return false
		// The page layout assumes the one-sample apron the builder writes.
		if m.overlap != 1 do return false
		axis := int(m.tile_cells) + int(m.overlap)
		if axis > axis_max do axis_max = axis
	}
	if axis_max <= 0 do return false

	pool^ = Terrain_Source_Pool {
		enabled          = true,
		desc             = desc^,
		samples_per_page = axis_max * axis_max,
		table            = make(map[[2]u32]int, TERRAIN_SOURCE_PAGE_CAP * 2, allocator),
		allocator        = allocator,
	}
	for i in 0 ..< TERRAIN_SOURCE_PAGE_CAP {
		pool.pages[i].samples = make([]f32, pool.samples_per_page, allocator)
		if pool.pages[i].samples == nil {
			terrain_source_pool_destroy(pool)
			return false
		}
	}
	return true
}

// terrain_source_mip_for_step picks the finest available mip that does not
// exceed a level block's sample stride. Because both are powers of two the
// block's world cells land exactly on that mip's lattice.
@(private)
terrain_source_mip_for_step :: proc(pool: ^Terrain_Source_Pool, level_step: int) -> int {
	n := int(pool.desc.mip_count)
	if n <= 0 do return -1
	best := -1
	for i in 0 ..< n {
		s := int(pool.desc.mips[i].step)
		if s > 0 && s <= level_step && (best < 0 || s > int(pool.desc.mips[best].step)) {
			best = i
		}
	}
	if best < 0 {
		best = 0
		for i in 1 ..< n {
			if pool.desc.mips[i].step < pool.desc.mips[best].step do best = i
		}
	}
	return best
}

@(private)
terrain_source_pool_page :: proc(
	pool: ^Terrain_Source_Pool,
	mip, tile: u32,
) -> ^Terrain_Source_Page {
	key := [2]u32{mip, tile}
	if idx, ok := pool.table[key]; ok {
		p := &pool.pages[idx]
		if p.valid && p.mip == mip && p.tile == tile {
			pool.clock += 1
			p.last_used = pool.clock
			return p
		}
		delete_key(&pool.table, key)
	}

	slot := -1
	for i in 0 ..< TERRAIN_SOURCE_PAGE_CAP {
		if !pool.pages[i].valid {
			slot = i
			break
		}
	}
	if slot < 0 {
		oldest := ~u64(0)
		for i in 0 ..< TERRAIN_SOURCE_PAGE_CAP {
			p := &pool.pages[i]
			if p.last_used < oldest {
				oldest = p.last_used
				slot = i
			}
		}
	}
	if slot < 0 do return nil

	p := &pool.pages[slot]
	if p.valid {
		delete_key(&pool.table, [2]u32{p.mip, p.tile})
		p.valid = false
	}
	if !pool.desc.read_tile(pool.desc.user, mip, tile, raw_data(p.samples)) do return nil
	pool.clock += 1
	p.mip = mip
	p.tile = tile
	p.last_used = pool.clock
	p.valid = true
	pool.table[key] = slot
	return p
}

@(private)
terrain_source_pool_sample_level :: proc(
	pool: ^Terrain_Source_Pool,
	mi: u32,
	ix, iz: int,
) -> f32 {
	m := pool.desc.mips[mi]
	t := int(m.tile_cells)
	last_x := int(m.tiles_x) * t
	last_z := int(m.tiles_z) * t
	cx := clamp(ix, 0, last_x)
	cz := clamp(iz, 0, last_z)
	tx := min(cx / t, int(m.tiles_x) - 1)
	tz := min(cz / t, int(m.tiles_z) - 1)
	tile := u32(tz * int(m.tiles_x) + tx)
	page := terrain_source_pool_page(pool, mi, tile)
	if page == nil do return 0

	axis := t + int(m.overlap)
	lx := clamp(cx - tx * t, 0, axis - 1)
	lz := clamp(cz - tz * t, 0, axis - 1)
	return page.samples[lz * axis + lx]
}

@(private)
terrain_source_pool_sample :: proc(
	pool: ^Terrain_Source_Pool,
	level_step, wx, wz: int,
) -> f32 {
	mi := terrain_source_mip_for_step(pool, level_step)
	if mi < 0 do return 0
	m := pool.desc.mips[mi]
	step := int(m.step)
	if step <= 0 do return 0

	// Floor-divide then clamp to the mip's sampled lattice. Cells outside the
	// world map to the edge samples the builder stored (heights[0] / heights[cells]).
	if level_step >= step {
		ix := terrain_floor_div(wx, step)
		iz := terrain_floor_div(wz, step)
		return terrain_source_pool_sample_level(pool, u32(mi), ix, iz)
	}

	// The block is finer than the finest available mip (e.g. a step-2 base step
	// sampled by the step-1 near block): interpolate between its lattice samples
	// so the surface stays smooth and agrees with the materialized physics field.
	gx := f32(wx) / f32(step)
	gz := f32(wz) / f32(step)
	x0 := int(math.floor_f32(gx))
	z0 := int(math.floor_f32(gz))
	tx := gx - f32(x0)
	tz := gz - f32(z0)
	h00 := terrain_source_pool_sample_level(pool, u32(mi), x0, z0)
	h10 := terrain_source_pool_sample_level(pool, u32(mi), x0 + 1, z0)
	h01 := terrain_source_pool_sample_level(pool, u32(mi), x0, z0 + 1)
	h11 := terrain_source_pool_sample_level(pool, u32(mi), x0 + 1, z0 + 1)
	return (h00 + (h10 - h00) * tx) * (1.0 - tz) + (h01 + (h11 - h01) * tx) * tz
}

// terrain_source_pool_sample_bilinear_mip samples an already-selected source mip
// so grid loops pay the mip lookup once. Caller holds state.source_lock.
@(private)
terrain_source_pool_sample_bilinear_mip :: proc(
	pool: ^Terrain_Source_Pool,
	mi: u32,
	m: Core.Terrain_Source_Mip,
	world_x, world_z: f32,
	origin: [3]f32,
	cell_size: f32,
) -> f32 {
	if pool == nil || !pool.enabled || !(cell_size > 0) do return 0
	step := max(int(m.step), 1)
	cells := f32(pool.desc.cells)
	fx := clamp((world_x - origin[0]) / cell_size, 0.0, cells)
	fz := clamp((world_z - origin[2]) / cell_size, 0.0, cells)
	gx := fx / f32(step)
	gz := fz / f32(step)
	x0 := int(math.floor_f32(gx))
	z0 := int(math.floor_f32(gz))
	tx := gx - f32(x0)
	tz := gz - f32(z0)
	h00 := terrain_source_pool_sample_level(pool, mi, x0, z0)
	h10 := terrain_source_pool_sample_level(pool, mi, x0 + 1, z0)
	h01 := terrain_source_pool_sample_level(pool, mi, x0, z0 + 1)
	h11 := terrain_source_pool_sample_level(pool, mi, x0 + 1, z0 + 1)
	return (h00 + (h10 - h00) * tx) * (1.0 - tz) + (h01 + (h11 - h01) * tx) * tz
}

// terrain_source_pool_sample_bilinear samples the finest source mip at a world
// position. The caller must hold state.source_lock for tiled sources.
@(private)
terrain_source_pool_sample_bilinear :: proc(
	pool: ^Terrain_Source_Pool,
	world_x, world_z: f32,
	origin: [3]f32,
	cell_size: f32,
) -> f32 {
	if pool == nil || !pool.enabled || !(cell_size > 0) do return 0
	mi := terrain_source_mip_for_step(pool, 1)
	if mi < 0 do return 0
	return terrain_source_pool_sample_bilinear_mip(
		pool, u32(mi), pool.desc.mips[mi], world_x, world_z, origin, cell_size,
	)
}

// terrain_source_sample resolves one world cell through the active source.
@(private)
terrain_source_sample :: proc(src: ^Terrain_Source, step, wx, wz: int) -> f32 {
	if src == nil do return 0
	if src.pool != nil do return terrain_source_pool_sample(src.pool, step, wx, wz)
	return terrain_clip_height_cell(src.heights, src.cells, wx, wz)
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

// terrain_ring_index maps a block-local sample index to its physical ring slot.
@(private)
terrain_ring_index :: #force_inline proc(i, ring, width: int) -> int {
	m := (i + ring) % width
	return m < 0 ? m + width : m
}

@(private)
terrain_floor_div :: #force_inline proc(a, b: int) -> int {
	q := a / b
	r := a % b
	if r != 0 && ((r < 0) != (b < 0)) do q -= 1
	return q
}

// terrain_aabb_scan_block is the per-leaf min/max scan TerrainBuild.comp used to do
// every frame. The CPU builds the cached AABB from it, and terrain_gpu_leaf_aabb
// reuses it for the debug/test mirrors.
@(private)
terrain_aabb_scan_block :: proc(
	block: []f32, width, step, base, block_x0, block_z0, ring_x, ring_z, ox, oz, q: int,
) -> (min_y, max_y: f32) {
	blx := (ox - block_x0) / step
	blz := (oz - block_z0) / step
	min_y = f32(1e30)
	max_y = f32(-1e30)
	for dz in -TERRAIN_MORPH_SCAN_MARGIN ..= q + TERRAIN_MORPH_SCAN_MARGIN {
		row := base + terrain_ring_index(blz + dz, ring_z, width) * width
		for dx in -TERRAIN_MORPH_SCAN_MARGIN ..= q + TERRAIN_MORPH_SCAN_MARGIN {
			h := block[row + terrain_ring_index(blx + dx, ring_x, width)]
			min_y = min(min_y, h)
			max_y = max(max_y, h)
		}
	}
	return
}

@(private)
terrain_aabb_sentinel_fill :: proc(aabb: []f32) {
	for i in 0 ..< len(aabb) {
		aabb[i] = (i % 2 == 0) ? f32(1e30) : f32(-1e30)
	}
}

// terrain_clip_aabb_cache_fill rebuilds one level's tight node AABBs and its
// conservative whole-block AABB. It runs only when the level block is rebuilt, so
// TerrainBuild.comp never scans heights per frame.
@(private)
terrain_clip_aabb_cache_fill :: proc(
	clip: ^Terrain_Clip_State,
	level, width, step, block_base, block_x0, block_z0, ring_x, ring_z, bx, bz: int,
) {
	if len(clip.aabb) < TERRAIN_AABB_TOTAL_FLOATS do return
	level_base := level * TERRAIN_AABB_LEVEL_FLOATS
	axis := int(TERRAIN_CHUNK_QUADS) << uint(level)
	center_x := terrain_floor_div(bx, axis)
	center_z := terrain_floor_div(bz, axis)
	origin_x := center_x - TERRAIN_AABB_CACHE_RADIUS
	origin_z := center_z - TERRAIN_AABB_CACHE_RADIUS
	q := int(TERRAIN_CHUNK_QUADS)
	for cz in 0 ..< TERRAIN_AABB_CACHE_WIDTH {
		for cx in 0 ..< TERRAIN_AABB_CACHE_WIDTH {
			ox := (origin_x + cx) * axis
			oz := (origin_z + cz) * axis
			min_y, max_y := terrain_aabb_scan_block(
				clip.blocks, width, step, block_base, block_x0, block_z0,
				ring_x, ring_z, ox, oz, q,
			)
			idx := level_base + (cz * TERRAIN_AABB_CACHE_WIDTH + cx) * 2
			clip.aabb[idx] = min_y
			clip.aabb[idx + 1] = max_y
		}
	}
	wide := level_base + TERRAIN_AABB_CACHE_FLOATS
	min_y := f32(1e30)
	max_y := f32(-1e30)
	for lz in 0 ..< width {
		row := block_base + lz * width
		for lx in 0 ..< width {
			h := clip.blocks[row + lx]
			min_y = min(min_y, h)
			max_y = max(max_y, h)
		}
	}
	clip.aabb[wide] = min_y
	clip.aabb[wide + 1] = max_y
}

// terrain_clip_aabb_pyramid_fill prepares the cache for the full-pyramid GPU path:
// the tight node grid is unavailable there, so every node falls back to the wide
// per-level AABB, computed from that level's whole grid.
@(private)
terrain_clip_aabb_pyramid_fill :: proc(clip: ^Terrain_Clip_State, cells: int) {
	if len(clip.aabb) < TERRAIN_AABB_TOTAL_FLOATS do return
	max_level := terrain_clip_max_level_for_cells(cells)
	for l in 0 ..= max_level {
		level_base := l * TERRAIN_AABB_LEVEL_FLOATS
		for i in 0 ..< TERRAIN_AABB_CACHE_FLOATS {
			clip.aabb[level_base + i] = (i % 2 == 0) ? f32(1e30) : f32(-1e30)
		}
		wide := level_base + TERRAIN_AABB_CACHE_FLOATS
		w := int(clip.gpu_width[l])
		base := int(clip.gpu_offset[l])
		min_y := f32(1e30)
		max_y := f32(-1e30)
		if w > 0 && base >= 0 && base + w * w <= len(clip.blocks) {
			for i in 0 ..< w * w {
				h := clip.blocks[base + i]
				min_y = min(min_y, h)
				max_y = max(max_y, h)
			}
		}
		clip.aabb[wide] = min_y
		clip.aabb[wide + 1] = max_y
	}
}

// terrain_clip_aabb_dense_fill precomputes the tight AABB of every node of every
// pyramid level. The full-pyramid GPU build is static (no camera recentre), so this
// runs only when the heights change and lets TerrainBuild.comp read a tight AABB by
// absolute node coordinate. Without it `aabb_dense == 0` and the shader falls back to
// the whole-level range for every node.
@(private)
terrain_clip_aabb_dense_fill :: proc(clip: ^Terrain_Clip_State, cells: int) {
	if len(clip.aabb) < TERRAIN_AABB_TOTAL_FLOATS + TERRAIN_AABB_DENSE_TOTAL_FLOATS do return
	max_level := terrain_clip_max_level_for_cells(cells)
	q := int(TERRAIN_CHUNK_QUADS)
	for l in 0 ..= max_level {
		step := 1 << uint(l)
		axis := q << uint(l)
		width := int(clip.gpu_width[l])
		base := int(clip.gpu_offset[l])
		if width <= 0 || base < 0 || base + width * width > len(clip.blocks) do continue
		node_axis := max((cells + axis - 1) / axis, 1)
		if node_axis > TERRAIN_AABB_DENSE_MAX_AXIS do continue
		level_base := TERRAIN_AABB_TOTAL_FLOATS + l * TERRAIN_AABB_DENSE_LEVEL_STRIDE
		for iz in 0 ..< node_axis {
			for ix in 0 ..< node_axis {
				min_y, max_y := terrain_aabb_scan_block(
					clip.blocks, width, step, base, 0, 0, 0, 0, ix * axis, iz * axis, q,
				)
				idx := level_base + (iz * node_axis + ix) * 2
				clip.aabb[idx] = min_y
				clip.aabb[idx + 1] = max_y
			}
		}
	}
}

// terrain_ring_spans splits a wrapped physical run of `length` samples starting
// at `start` into up to two contiguous [lo, hi) ranges.
@(private)
terrain_ring_spans :: #force_inline proc(start, length, width: int) -> (a0, a1, b0, b1: int) {
	if length <= 0 do return 0, 0, 0, 0
	end := start + length
	if end <= width do return start, end, 0, 0
	return start, width, 0, end - width
}

@(private)
terrain_dirty_add :: #force_inline proc(d: ^Terrain_Block_Dirty, x0, y0, x1, y1: int) {
	if d.count >= u32(len(d.rects)) || x1 <= x0 || y1 <= y0 do return
	d.rects[d.count] = Terrain_Block_Rect{i32(x0), i32(y0), i32(x1), i32(y1)}
	d.count += 1
}

// terrain_clip_block_fill fills one level's height block. The block is a ring: a
// world sample at local index i lives at physical slot (i + ring) % width, so a
// recentre only writes the newly exposed rows/columns and leaves the overlap at
// the same physical slots. The caller has already copied the previous physical
// block into `block` when `full` is false. Returns the physical strips written so
// the frame-slot uploader can copy just those into the GPU buffer.
@(private)
terrain_clip_block_fill :: proc(
	block: []f32,
	src: ^Terrain_Source,
	width, step: int,
	block_x0, block_z0: int,
	ring_x, ring_z: int,
	shift_x, shift_z: int,
	full: bool,
) -> Terrain_Block_Dirty {
	dirty: Terrain_Block_Dirty
	if full {
		for lz in 0 ..< width {
			wz := block_z0 + lz * step
			row := lz * width
			for lx in 0 ..< width {
				block[row + lx] = terrain_source_sample(src, step, block_x0 + lx * step, wz)
			}
		}
		dirty.full = true
		return dirty
	}

	// New local indices: the window moved by `shift` samples, so the samples whose
	// old index fell outside [0, width) are the new strips.
	xlo, xhi := 0, 0
	switch {
	case shift_x > 0: xlo, xhi = width - shift_x, width
	case shift_x < 0: xlo, xhi = 0, -shift_x
	}
	zlo, zhi := 0, 0
	switch {
	case shift_z > 0: zlo, zhi = width - shift_z, width
	case shift_z < 0: zlo, zhi = 0, -shift_z
	}

	// Newly exposed X strip for every local row.
	if xhi > xlo {
		start := terrain_ring_index(xlo, ring_x, width)
		a0, a1, b0, b1 := terrain_ring_spans(start, xhi - xlo, width)
		terrain_dirty_add(&dirty, a0, 0, a1, width)
		if b1 > b0 do terrain_dirty_add(&dirty, b0, 0, b1, width)
		for lz in 0 ..< width {
			wz := block_z0 + lz * step
			row := terrain_ring_index(lz, ring_z, width) * width
			for lx in xlo ..< xhi {
				px := terrain_ring_index(lx, ring_x, width)
				block[row + px] = terrain_source_sample(src, step, block_x0 + lx * step, wz)
			}
		}
	}

	// Newly exposed Z strip for every local column (the corner is written twice;
	// both writes sample the same world cell).
	if zhi > zlo {
		start := terrain_ring_index(zlo, ring_z, width)
		a0, a1, b0, b1 := terrain_ring_spans(start, zhi - zlo, width)
		terrain_dirty_add(&dirty, 0, a0, width, a1)
		if b1 > b0 do terrain_dirty_add(&dirty, 0, b0, width, b1)
		for lz in zlo ..< zhi {
			wz := block_z0 + lz * step
			row := terrain_ring_index(lz, ring_z, width) * width
			for lx in 0 ..< width {
				px := terrain_ring_index(lx, ring_x, width)
				block[row + px] = terrain_source_sample(src, step, block_x0 + lx * step, wz)
			}
		}
	}
	return dirty
}

// terrain_clip_fill_level_blocks fills the camera-windowed per-level blocks into
// `clip.blocks` and records each level's block origin, ring offset and the strips
// this build wrote. Shared by the CPU reference build and the GPU windowed build.
// `structure_same` lets it advance the ring and resample only the new strips.
@(private)
terrain_clip_fill_level_blocks :: proc(
	clip: ^Terrain_Clip_State,
	req: ^Terrain_Clip_Request,
	cells: int,
	eye_cell_x, eye_cell_z: f32,
	structure_same: bool,
	block_base: ^[TERRAIN_CLIP_LEVELS]int,
	block_x0: ^[TERRAIN_CLIP_LEVELS]int,
	block_z0: ^[TERRAIN_CLIP_LEVELS]int,
	ring_x: ^[TERRAIN_CLIP_LEVELS]int,
	ring_z: ^[TERRAIN_CLIP_LEVELS]int,
) {
	prev := &req.prev
	width := int(TERRAIN_CLIP_WIDTH)
	apron := int(TERRAIN_CLIP_APRON)

	// A request without a tiled source reads the authored full field directly
	// (the exact test oracle).
	local_src: Terrain_Source
	src := req.source
	if src == nil {
		local_src = Terrain_Source{heights = req.heights, cells = cells}
		src = &local_src
	}

	// The rolling fill shifts the target's existing samples, so a two-buffer build
	// must start from the published blocks. An in-place rebuild already owns them.
	if structure_same {
		blocks_to_copy := min(int(prev.level_count), int(clip.level_count))
		for l in 0 ..< blocks_to_copy {
			src := prev.blocks[l * int(TERRAIN_CLIP_SAMPLES):]
			dst := clip.blocks[l * int(TERRAIN_CLIP_SAMPLES):]
			if raw_data(src) == raw_data(dst) do continue
			mem.copy(raw_data(dst), raw_data(src), int(TERRAIN_CLIP_SAMPLES) * size_of(f32))
		}
		// Unchanged levels keep their cached AABBs; changed levels are rebuilt below.
		if len(prev.aabb) == len(clip.aabb) && len(clip.aabb) > 0 {
			mem.copy(raw_data(clip.aabb), raw_data(prev.aabb), len(clip.aabb) * size_of(f32))
		}
	}

	// Per-level camera-windowed height blocks. Only the sample indices a chunk reads
	// move with the camera; its world positions come from its own origin and step, so
	// recentring these blocks cannot move the surface.
	for l in 0 ..< int(clip.level_count) {
		step := 1 << uint(l)
		half_block := int(TERRAIN_CLIP_GRID) / 2
		bx := int(math.floor(f64(eye_cell_x) / f64(step) + 0.5)) * step
		bz := int(math.floor(f64(eye_cell_z) / f64(step) + 0.5)) * step
		block_x0_l := bx - half_block*step - apron*step
		block_z0_l := bz - half_block*step - apron*step
		block_base_l := l * int(TERRAIN_CLIP_SAMPLES)
		changed := !structure_same || prev.level_center[l] != [2]i32{i32(bx), i32(bz)}
		if changed {
			shift_x, shift_z := 0, 0
			full := !structure_same
			if structure_same {
				shift_x = (bx - int(prev.level_center[l].x)) / step
				shift_z = (bz - int(prev.level_center[l].y)) / step
				// A jump at least as large as the window has no overlap; resample it all.
				if shift_x <= -width || shift_x >= width || shift_z <= -width || shift_z >= width {
					full = true
				}
			}
			ring_x_l, ring_z_l := 0, 0
			if !full {
				ring_x_l = terrain_ring_index(shift_x, int(prev.level_ring_x[l]), width)
				ring_z_l = terrain_ring_index(shift_z, int(prev.level_ring_z[l]), width)
			}
			block := clip.blocks[block_base_l:block_base_l + int(TERRAIN_CLIP_SAMPLES)]
			clip.level_dirty[l] = terrain_clip_block_fill(
				block, src, width, step, block_x0_l, block_z0_l,
				ring_x_l, ring_z_l, shift_x, shift_z, full,
			)
			clip.level_ring_x[l] = i32(ring_x_l)
			clip.level_ring_z[l] = i32(ring_z_l)
			if clip.gpu_windowed {
				terrain_clip_aabb_cache_fill(
					clip, l, width, step, block_base_l, block_x0_l, block_z0_l,
					ring_x_l, ring_z_l, bx, bz,
				)
			}
			// Key the per-level upload generation to the monotonic build generation so
			// it never collides with a stale slot after a terrain re-publish.
			clip.level_generation[l] = clip.build_generation
		} else {
			// Unchanged block: carry the ring and generation forward so a slot that
			// already uploaded it can skip the copy (the content is identical).
			clip.level_ring_x[l] = prev.level_ring_x[l]
			clip.level_ring_z[l] = prev.level_ring_z[l]
			clip.level_dirty[l] = {}
			clip.level_generation[l] = prev.level_generation[l]
		}
		clip.level_center[l] = [2]i32{i32(bx), i32(bz)}
		block_base^[l] = block_base_l
		block_x0^[l] = block_x0_l
		block_z0^[l] = block_z0_l
		ring_x^[l] = int(clip.level_ring_x[l])
		ring_z^[l] = int(clip.level_ring_z[l])
	}
}

// Terrain_Clip_Build carries the state shared by the recursive quadtree walk.
@(private)
Terrain_Clip_Build :: struct {
	clip:       ^Terrain_Clip_State,
	cells:      int,
	eye_x:      f32, // camera in world cells
	eye_z:      f32,
	// view_cells is the base view distance in cells (<= 0 disables the cutoff);
	// view_margin is the extra ring drawn beyond it.
	view_cells:  f32,
	view_margin: f32,
	q:          int,
	width:      int,
	block_base: [TERRAIN_CLIP_LEVELS]int,
	block_x0:   [TERRAIN_CLIP_LEVELS]int,
	block_z0:   [TERRAIN_CLIP_LEVELS]int,
	ring_x:     [TERRAIN_CLIP_LEVELS]int,
	ring_z:     [TERRAIN_CLIP_LEVELS]int,
	overflow:   bool,
	// bounds_valid: the previous build sampled the same heights (same revision),
	// so a surviving leaf's cached AABB can be reused instead of rescanned.
	bounds_valid: bool,
}

// terrain_leaf_hash mixes a (level, ix, iz) key into a probe start.
@(private)
terrain_leaf_hash :: #force_inline proc(level, ix, iz: i32) -> u32 {
	h := (u64(u32(ix)) * 0x9E3779B97F4A7C15) ~ (u64(u32(iz)) * 0xC2B2AE3D27D4EB4F) ~
		(u64(u32(level)) * 0x165667B19E3779F9)
	h ~= h >> 32
	return u32(h)
}

// terrain_leaf_slot answers the index of (level,ix,iz) in the previous build's
// leaf set, or -1. O(1) via the open-addressing slot table.
@(private)
terrain_leaf_slot :: proc(clip: ^Terrain_Clip_State, level, ix, iz: int) -> int {
	n := len(clip.leaf_slots)
	if n == 0 do return -1
	mask := u32(n - 1)
	i := terrain_leaf_hash(i32(level), i32(ix), i32(iz)) & mask
	for _ in 0 ..< u32(n) {
		v := clip.leaf_slots[i]
		if v == 0 do return -1
		// A slot may be stale (e.g. left over from a uniform build that reset
		// leaf_key_count without clearing the table); treat an out-of-range index
		// as empty so a transition cannot read a bogus key.
		if int(v - 1) >= int(clip.leaf_key_count) {
			i = (i + 1) & mask
			continue
		}
		k := &clip.leaf_keys[int(v - 1)]
		if int(k.level) == level && int(k.ix) == ix && int(k.iz) == iz do return int(v - 1)
		i = (i + 1) & mask
	}
	return -1
}

// terrain_leaf_has reports whether the previous build left a leaf at (level,ix,iz).
@(private)
terrain_leaf_has :: proc(clip: ^Terrain_Clip_State, level, ix, iz: int) -> bool {
	return terrain_leaf_slot(clip, level, ix, iz) >= 0
}

// terrain_leaf_slots_rebuild refills the open-addressing index from leaf_keys.
@(private)
terrain_leaf_slots_rebuild :: proc(clip: ^Terrain_Clip_State) {
	n := len(clip.leaf_slots)
	if n == 0 do return
	mem.zero_slice(clip.leaf_slots)
	mask := u32(n - 1)
	for i in 0 ..< int(clip.leaf_key_count) {
		k := clip.leaf_keys[i]
		slot := terrain_leaf_hash(k.level, k.ix, k.iz) & mask
		for clip.leaf_slots[slot] != 0 do slot = (slot + 1) & mask
		clip.leaf_slots[slot] = u32(i + 1)
	}
}

// terrain_clip_leaf_level_at_cell returns the level of the leaf covering world
// cell (cx,cz), or -1 if the cell is outside the authored square or uncovered.
// Leaves partition the square, so exactly one level answers true.
@(private)
terrain_clip_leaf_level_at_cell :: proc(
	clip: ^Terrain_Clip_State,
	cells, cx, cz, max_level: int,
) -> int {
	if cx < 0 || cz < 0 || cx >= cells || cz >= cells do return -1
	for l in 0 ..= max_level {
		sz := int(TERRAIN_CHUNK_QUADS) << uint(l)
		if terrain_leaf_has(clip, l, cx / sz, cz / sz) do return l
	}
	return -1
}

// terrain_clip_make_leaf builds one world-anchored leaf descriptor and its tight
// AABB. Shared by the distance traversal and the LOD-balance pass.
@(private)
terrain_clip_make_leaf :: proc(ctx: ^Terrain_Clip_Build, level, ix, iz: int) -> Terrain_Cull_Chunk {
	clip := ctx.clip
	q := ctx.q
	step := 1 << uint(level)
	sz := q * step
	ox := ix * sz
	oz := iz * sz
	base := ctx.block_base[level]
	width := ctx.width
	ring_x := ctx.ring_x[level]
	ring_z := ctx.ring_z[level]
	// Unwrapped block-local sample index of the chunk's first vertex. The block is
	// a ring, so each sample is wrapped to its physical slot below; window coverage
	// guarantees the footprint (plus scan margin) lies inside the window.
	blx := (ox - ctx.block_x0[level]) / step
	blz := (oz - ctx.block_z0[level]) / step
	min_y := f32(1e30)
	max_y := f32(-1e30)
	// A leaf that existed in the previous build (same heights) keeps the exact AABB
	// it already had: bounds depend only on the world cells it samples, which are
	// fixed by (level, ix, iz). This avoids rescanning (q+1)^2 samples for every
	// unchanged leaf on every camera cell crossing, the dominant rebuild cost.
	if ctx.bounds_valid {
		if slot := terrain_leaf_slot(clip, level, ix, iz); slot >= 0 {
			k := clip.leaf_keys[slot]
			min_y = k.min_y
			max_y = k.max_y
		}
	}
	if min_y > max_y {
		// Scan a margin around the leaf. The height-only geomorph and the morph-aware
		// weld ease a vertex toward a coarser neighbour's rendered edge, which
		// interpolates coarse-lattice samples up to one coarse-parent spacing (a few
		// block samples) outside the leaf's own footprint. A bounds scan limited to the
		// footprint could then be too tight and let the GPU frustom-cull a chunk that is
		// in fact visible - a one-frame hole. TERRAIN_MORPH_SCAN_MARGIN covers the
		// balanced quadtree's <= one coarser level with room to spare.
		for dz in -TERRAIN_MORPH_SCAN_MARGIN ..= q + TERRAIN_MORPH_SCAN_MARGIN {
			row := base + terrain_ring_index(blz + dz, ring_z, width) * width
			for dx in -TERRAIN_MORPH_SCAN_MARGIN ..= q + TERRAIN_MORPH_SCAN_MARGIN {
				h := clip.blocks[row + terrain_ring_index(blx + dx, ring_x, width)]
				min_y = min(min_y, h)
				max_y = max(max_y, h)
			}
		}
	}
	return Terrain_Cull_Chunk {
		coord       = {i32(ox), i32(oz)},
		size        = {u32(sz), u32(sz)},
		min_y       = min_y,
		max_y       = max_y,
		first_index = 0,
		index_count = clip.index_count,
		page        = {i32(base), i32(ctx.block_x0[level]), i32(ctx.block_z0[level]), i32(width)},
		step        = u32(step),
		segments    = u32(q),
	}
}

@(private)
terrain_clip_emit_leaf :: proc(ctx: ^Terrain_Clip_Build, level, ix, iz: int) {
	clip := ctx.clip
	if int(clip.chunk_count) >= TERRAIN_CHUNK_CAP {
		ctx.overflow = true
		return
	}
	clip.chunks[clip.chunk_count] = terrain_clip_make_leaf(ctx, level, ix, iz)
	clip.chunk_count += 1
}

// terrain_clip_rebuild_leaf_index rebuilds the (level, ix, iz) -> leaf index from
// the current chunk set. Used after the traversal, after each balance pass and by
// the weld probe.
@(private)
terrain_clip_rebuild_leaf_index :: proc(clip: ^Terrain_Clip_State) {
	clip.leaf_key_count = 0
	for i in 0 ..< int(clip.chunk_count) {
		if int(clip.leaf_key_count) >= len(clip.leaf_keys) do break
		c := &clip.chunks[i]
		level := 0
		for s := c.step; s > 1; s >>= 1 do level += 1
		sz := int(TERRAIN_CHUNK_QUADS) << uint(level)
		clip.leaf_keys[clip.leaf_key_count] = Terrain_Leaf_Key {
			ix    = c.coord[0] / i32(sz),
			iz    = c.coord[1] / i32(sz),
			level = i32(level),
			min_y = c.min_y,
			max_y = c.max_y,
		}
		clip.leaf_key_count += 1
	}
	terrain_leaf_slots_rebuild(clip)
}

// terrain_clip_balance enforces a restricted quadtree: adjacent leaves may differ
// by at most one level. Without this, hysteresis can briefly hold a coarse leaf
// next to a finer region 2-3 levels down; the static edge weld then has to pull
// the fine edge onto a much coarser chord over a band `coarseStep` wide, which
// reads as a large transient notch/gap along the LOD boundary. Splitting the
// offending leaf (its four children are one level finer) bounds both the weld
// band and the chord error to a single LOD step.
@(private)
terrain_clip_balance :: proc(ctx: ^Terrain_Clip_Build, max_level: int) {
	clip := ctx.clip
	q := ctx.q
	for _ in 0 ..= max_level {
		terrain_clip_rebuild_leaf_index(clip)
		any_split := false
		dst := clip.chunks_alt
		dst_count := 0
		for i in 0 ..< int(clip.chunk_count) {
			c := &clip.chunks[i]
			level := 0
			for s := c.step; s > 1; s >>= 1 do level += 1
			cx0 := int(c.coord[0])
			cz0 := int(c.coord[1])
			sx := int(c.size[0])
			szz := int(c.size[1])
			need_split := false
			if level > 0 {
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
						if px < 0 || pz < 0 || px >= ctx.cells || pz >= ctx.cells do continue
						nl := terrain_clip_leaf_level_at_cell(clip, ctx.cells, px, pz, max_level)
						if nl >= 0 && nl <= level - 2 {
							need_split = true
							break
						}
					}
					if need_split do break
				}
			}
			if need_split {
				any_split = true
				ci := cx0 / (q << uint(level))
				cj := cz0 / (q << uint(level))
				child_sz := q << uint(level - 1)
				for dz in 0 ..< 2 {
					for dx in 0 ..< 2 {
						cox := (2*ci + dx) * child_sz
						coz := (2*cj + dz) * child_sz
						// Children wholly outside the authored square contribute nothing.
						if cox >= ctx.cells || coz >= ctx.cells || cox + child_sz <= 0 || coz + child_sz <= 0 do continue
						if dst_count >= len(dst) {
							ctx.overflow = true
							break
						}
						dst[dst_count] = terrain_clip_make_leaf(ctx, level - 1, 2*ci + dx, 2*cj + dz)
						dst_count += 1
					}
					if ctx.overflow do break
				}
			} else {
				if dst_count >= len(dst) {
					ctx.overflow = true
					break
				}
				dst[dst_count] = c^
				dst_count += 1
			}
			if ctx.overflow do break
		}
		if ctx.overflow do break
		clip.chunks, clip.chunks_alt = dst, clip.chunks
		clip.chunk_count = u32(dst_count)
		if !any_split do break
	}
}

// terrain_clip_emit_node subdivides a quadtree node while the camera is close
// enough, otherwise emits it as a leaf. The selection distance is planar (XZ): LOD
// must not change as the camera's height changes, or the whole surface would
// breathe under vertical motion. A node that was a leaf last build must be pulled
// TERRAIN_LOD_HYSTERESIS closer before it splits, so hovering at a threshold cannot
// flip it every update; the static weld keeps a held node watertight because it
// follows the actual neighbour level, not a distance band.
@(private)
terrain_clip_emit_node :: proc(ctx: ^Terrain_Clip_Build, level, ix, iz: int) {
	if ctx.overflow do return
	sz := ctx.q << uint(level)
	ox := ix * sz
	oz := iz * sz
	// A node wholly outside the authored square contributes nothing.
	if ox >= ctx.cells || oz >= ctx.cells || ox + sz <= 0 || oz + sz <= 0 do return

	// Planar (XZ) Euclidean distance from the camera to the node square, in cells.
	gx := f32(0)
	if ctx.eye_x < f32(ox) {
		gx = f32(ox) - ctx.eye_x
	} else if ctx.eye_x > f32(ox + sz) {
		gx = ctx.eye_x - f32(ox + sz)
	}
	gz := f32(0)
	if ctx.eye_z < f32(oz) {
		gz = f32(oz) - ctx.eye_z
	} else if ctx.eye_z > f32(oz + sz) {
		gz = ctx.eye_z - f32(oz + sz)
	}
	dist := math.sqrt(gx * gx + gz * gz)
	if ctx.view_cells > 0 {
		// Draw a coarse ring out to view + margin so the outer boundary falls beyond
		// the fog cutoff instead of popping at the view distance. A leaf emitted last
		// build survives one extra ring so hovering at the cutoff cannot toggle it
		// every update.
		limit := ctx.view_cells + ctx.view_margin
		if dist > limit {
			if !(dist <= limit + ctx.view_margin && terrain_leaf_has(ctx.clip, level, ix, iz)) do return
		}
	}

	if level > int(TERRAIN_LOD_BASE_LEVEL_RUNTIME) {
		thresh := f32(TERRAIN_LOD_SUBDIVIDE_RUNTIME) * f32(sz) * terrain_lod_jitter_scale(level, ix, iz)
		// Hysteresis: a node that was already subdivided splits at the full distance,
		// but a node that was a leaf must be pulled this much closer before it splits,
		// so a boundary-hovering camera cannot flip it every frame.
		if terrain_leaf_has(ctx.clip, level, ix, iz) {
			thresh *= f32(TERRAIN_LOD_HYSTERESIS)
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


// terrain_clip_edge_neighbour_level samples the leaf set just outside an edge at
// eight interior points and returns the coarsest covering leaf level, or 0 when
// none of them abuts a coarser leaf (0 is the "no weld" sentinel). A single
// midpoint probe can miss a coarser neighbour when part of the edge falls outside
// the emitted set (view cutoff / hysteresis survival), which left an unwelded
// T-junction crack; sampling densely along the whole edge makes the weld flag
// follow the actual neighbour over its extent, including a split edge that only
// partly abuts the coarser leaf.
@(private)
terrain_clip_edge_neighbour_level :: proc(
	clip: ^Terrain_Clip_State, cells, max_level: int,
	x0, z0, x1, z1, own_level: int,
) -> int {
	best := 0
	for k in 0 ..< 8 {
		t16 := 2 * k + 1 // 1/16, 3/16, ... 15/16 along the edge
		cx := x0 + (x1 - x0) * t16 / 16
		cz := z0 + (z1 - z0) * t16 / 16
		nl := terrain_clip_leaf_level_at_cell(clip, cells, cx, cz, max_level)
		if nl > own_level && nl > best do best = nl
	}
	return best
}

// terrain_clip_corner_terminal_level follows the corner weld chain around world
// corner (px, pz), starting in the coarse leaf quadrant containing (bx, bz), to
// the level of the leaf whose own morphed vertex all welds converge to. The
// stored corner target is that terminal level, so a fine edge reproduces a
// multi-level corner chain (GPU predicate leaves up to three levels of imbalance).
@(private)
terrain_clip_corner_terminal_level :: proc(
	clip: ^Terrain_Clip_State, cells, max_level: int,
	px, pz, bx, bz, coarse_level: int,
) -> int {
	q := 0
	if bx >= px do q |= 1
	if bz >= pz do q |= 2
	lv: [4]int
	lv[0] = terrain_clip_leaf_level_at_cell(clip, cells, px - 1, pz - 1, max_level)
	lv[1] = terrain_clip_leaf_level_at_cell(clip, cells, px, pz - 1, max_level)
	lv[2] = terrain_clip_leaf_level_at_cell(clip, cells, px - 1, pz, max_level)
	lv[3] = terrain_clip_leaf_level_at_cell(clip, cells, px, pz, max_level)
	cur := lv[q]
	if cur < 0 do cur = coarse_level
	for _ in 0 ..< 4 {
		qx := q ~ 1
		qz := q ~ 2
		lx, lz := lv[qx], lv[qz]
		cx := lx > cur
		cz := lz > cur
		if !cx && !cz do break
		// On a tie the vertex shader prefers the X edge (gather order -X,+X,-Z,+Z).
		if cx && (!cz || lx <= lz) {
			q, cur = qx, lx
		} else {
			q, cur = qz, lz
		}
	}
	return cur
}

// terrain_clip_coarse_perp_levels resolves, for the coarse leaf C across
// `edge_id` (0 -X, 1 +X, 2 -Z, 3 +Z), the perpendicular weld band level and the
// corner chain terminal level at both endpoints, so a fine chunk can reproduce
// C's own corner weld at multi-level corners.
@(private)
terrain_clip_coarse_perp_levels :: proc(
	clip: ^Terrain_Clip_State, cells, max_level: int,
	edge_id, cx0, cz0, sx, szz, coarse_level: int,
) -> (neg_lvl, pos_lvl, neg_term, pos_term: u32) {
	side_c := int(TERRAIN_CHUNK_QUADS) << uint(coarse_level)
	switch edge_id {
	case 0, 1:
		mid_z := cz0 + szz / 2
		cz_c := terrain_floor_div(mid_z, side_c) * side_c
		cx_c := edge_id == 0 ? cx0 - side_c : cx0 + sx
		edge_x := edge_id == 0 ? cx0 : cx0 + sx
		neg_lvl = u32(terrain_clip_edge_neighbour_level(clip, cells, max_level, cx_c, cz_c - 1, cx_c + side_c, cz_c - 1, coarse_level))
		pos_lvl = u32(terrain_clip_edge_neighbour_level(clip, cells, max_level, cx_c, cz_c + side_c, cx_c + side_c, cz_c + side_c, coarse_level))
		bx := edge_id == 0 ? edge_x - 1 : edge_x
		if neg_lvl > 0 {
			neg_term = u32(terrain_clip_corner_terminal_level(clip, cells, max_level, edge_x, cz_c, bx, cz_c, coarse_level))
		}
		if pos_lvl > 0 {
			pos_term = u32(terrain_clip_corner_terminal_level(clip, cells, max_level, edge_x, cz_c + side_c, bx, cz_c + side_c - 1, coarse_level))
		}
	case 2, 3:
		mid_x := cx0 + sx / 2
		cx_c := terrain_floor_div(mid_x, side_c) * side_c
		cz_c := edge_id == 2 ? cz0 - side_c : cz0 + szz
		edge_z := edge_id == 2 ? cz0 : cz0 + szz
		neg_lvl = u32(terrain_clip_edge_neighbour_level(clip, cells, max_level, cx_c - 1, cz_c, cx_c - 1, cz_c + side_c, coarse_level))
		pos_lvl = u32(terrain_clip_edge_neighbour_level(clip, cells, max_level, cx_c + side_c, cz_c, cx_c + side_c, cz_c + side_c, coarse_level))
		bz := edge_id == 2 ? edge_z - 1 : edge_z
		if neg_lvl > 0 {
			neg_term = u32(terrain_clip_corner_terminal_level(clip, cells, max_level, cx_c, edge_z, cx_c, bz, coarse_level))
		}
		if pos_lvl > 0 {
			pos_term = u32(terrain_clip_corner_terminal_level(clip, cells, max_level, cx_c + side_c, edge_z, cx_c + side_c - 1, bz, coarse_level))
		}
	}
	return
}

@(private)
terrain_clip_pack_corner_meta :: proc(imm, term: u32) -> u32 {
	return (imm & 0xF) | ((term & 0xF) << 4)
}

// terrain_clip_is_uniform reports whether a world of `cells` fits as one static
// full-resolution block grid (no LOD, no camera-driven rebuild).
@(private)
terrain_clip_is_uniform :: proc(cells: int) -> bool {
	q := int(TERRAIN_CHUNK_QUADS)
	field_samples := (cells + 1) * (cells + 1)
	level_budget := int(TERRAIN_CLIP_SAMPLES) * int(TERRAIN_CLIP_LEVELS)
	chunks_axis := (cells + q - 1) / q
	return cells <= TERRAIN_UNIFORM_MAX_CELLS &&
		field_samples <= level_budget &&
		chunks_axis * chunks_axis <= int(TERRAIN_CHUNK_CAP)
}

// terrain_clip_use_uniform reports whether an instance can use the static
// full-resolution grid. A coarse near LOD needs the quadtree, so any base level
// above 0 routes even small worlds through the LOD build.
@(private)
terrain_clip_use_uniform :: proc(cells: int, has_source: bool) -> bool {
	return !has_source && TERRAIN_LOD_BASE_LEVEL_RUNTIME == 0 && terrain_clip_is_uniform(cells)
}

// terrain_clip_center_cell snaps the planar eye to the finest cell centre; it is
// the rebuild gate and the block centre.
@(private)
terrain_clip_center_cell :: proc(origin: [3]f32, cell, eye_x, eye_z: f32) -> [2]i32 {
	ex := (eye_x - origin.x) / cell
	ez := (eye_z - origin.z) / cell
	return {i32(math.floor(f64(ex) + 0.5)), i32(math.floor(f64(ez) + 0.5))}
}

// terrain_clip_up_to_date reports whether the published clip already matches the
// requested camera cell, view distance and height revision.
@(private)
terrain_clip_up_to_date :: proc(
	clip: ^Terrain_Clip_State, revision: u64, view_distance: f32,
	center: [2]i32, uniform: bool,
) -> bool {
	if !(clip.valid && clip.build_revision == revision && clip.uniform == uniform) do return false
	if uniform do return true
	// Full-pyramid GPU build: the leaf set is rebuilt from the camera every frame on
	// the GPU and the pyramid only depends on the heights, so nothing camera-driven
	// needs a CPU rebuild. The windowed GPU build DOES follow the camera (its blocks
	// recentre on a cell crossing), so it falls through to the same gate as the CPU
	// path below.
	if clip.gpu_build && !clip.gpu_windowed do return true
	return clip.build_view_distance == view_distance &&
		clip.build_lod_subdivide == TERRAIN_LOD_SUBDIVIDE_RUNTIME &&
		clip.center_cell == center
}

// terrain_clip_state_ready reports whether the instance fields and both clip
// buffers are allocated.
@(private)
terrain_clip_state_ready :: proc(state: ^Terrain_Mesh_State) -> bool {
	if int(state.cells) <= 0 || !(state.cell_size > 0) do return false
	if len(state.heights) == 0 && !state.source_enabled do return false
	clip := &state.clip
	if len(clip.blocks) == 0 || len(clip.aabb) == 0 || len(clip.chunks) == 0 || len(clip.chunks_alt) == 0 ||
	   len(clip.leaf_keys) == 0 || len(clip.leaf_slots) == 0 {
		return false
	}
	build := &state.clip_build
	return len(build.blocks) != 0 && len(build.aabb) != 0 && len(build.chunks) != 0 && len(build.chunks_alt) != 0 &&
		len(build.leaf_keys) != 0 && len(build.leaf_slots) != 0
}

// terrain_clip_build_pyramid fills the per-level full height pyramid the GPU build
// samples: level L is the authored field strided by 2^L cells, stored contiguously at
// gpu_offset[L]. No camera state is involved, so it only reruns when the heights change.
@(private)
terrain_clip_build_pyramid :: proc(clip: ^Terrain_Clip_State, req: ^Terrain_Clip_Request, cells: int) -> bool {
	samples := terrain_pyramid_samples(cells)
	if samples <= 0 || samples > len(clip.blocks) do return false
	max_level := terrain_clip_max_level_for_cells(cells)
	clip.gpu_build = true
	clip.gpu_windowed = false
	clip.gpu_levels = u32(max_level + 1)
	clip.gpu_max_level = u32(max_level)
	clip.gpu_samples = u32(samples)
	clip.uniform = false
	clip.uniform_samples = 0
	clip.chunk_count = 0
	clip.level_count = u32(max_level + 1)
	offset := 0
	for l in 0 ..= max_level {
		step := 1 << uint(l)
		w := cells / step + 1
		clip.gpu_offset[l] = u32(offset)
		clip.gpu_width[l] = u32(w)
		grid := clip.blocks[offset : offset + w * w]
		for lz in 0 ..< w {
			srcrow := (lz * step) * (cells + 1)
			row := lz * w
			for lx in 0 ..< w {
				grid[row + lx] = req.heights[srcrow + lx * step]
			}
		}
		offset += w * w
	}
	terrain_clip_aabb_pyramid_fill(clip, cells)
	terrain_clip_aabb_dense_fill(clip, cells)
	clip.gpu_generation = clip.build_generation
	clip.valid = samples > 0
	return clip.valid
}

// terrain_clip_build_windowed fills the camera-windowed per-level blocks and stops.
// TerrainBuild.comp selects the leaf set on the GPU from these blocks (and the live
// camera) each frame, so there is no CPU traversal. Unlike the pyramid this is O(1)
// memory, so it works for any world size; the vertex shader already samples windowed
// blocks through the chunk `page` field (block base, block x0/z0, width).
@(private)
terrain_clip_build_windowed :: proc(
	clip: ^Terrain_Clip_State,
	req: ^Terrain_Clip_Request,
	cells: int,
	eye_cell_x, eye_cell_z: f32,
) -> bool {
	prev := &req.prev
	// Roll the previous windows only when the previous build was the same windowed
	// quadtree over the same revision and view distance.
	structure_same := prev.valid && !prev.uniform && prev.gpu_windowed &&
		prev.build_revision == req.revision &&
		prev.build_view_distance == req.view_distance
	max_level := terrain_clip_max_level_for_cells(cells)
	level_count := max_level + 1
	clip.level_count = u32(level_count)
	clip.uniform = false
	clip.uniform_samples = 0
	clip.chunk_count = 0
	clip.gpu_build = true
	clip.gpu_windowed = true
	clip.gpu_levels = u32(level_count)
	clip.gpu_max_level = u32(max_level)
	clip.gpu_samples = 0
	clip.gpu_generation = clip.build_generation
	for l in 0 ..< level_count {
		clip.gpu_offset[l] = u32(l * int(TERRAIN_CLIP_SAMPLES))
		clip.gpu_width[l] = u32(int(TERRAIN_CLIP_WIDTH))
	}
	block_base, block_x0, block_z0: [TERRAIN_CLIP_LEVELS]int
	block_ring_x, block_ring_z: [TERRAIN_CLIP_LEVELS]int
	terrain_clip_fill_level_blocks(
		clip, req, cells, eye_cell_x, eye_cell_z, structure_same,
		&block_base, &block_x0, &block_z0, &block_ring_x, &block_ring_z,
	)
	for l in 0 ..< level_count {
		clip.gpu_block_x0[l] = i32(block_x0[l])
		clip.gpu_block_z0[l] = i32(block_z0[l])
	}
	clip.valid = level_count > 0
	return clip.valid
}

// terrain_clip_build_into builds `dst` from an immutable request snapshot. It is
// the only build body: the synchronous test path calls it on the published clip,
// the worker calls it on `clip_build`. `req.prev` supplies the previous leaf set
// (hysteresis, view-ring survival, cached AABBs) and the height blocks to roll.
// When the caller is the same clip (in-place rebuild) those arrays alias and the
// copy/seed steps are skipped; otherwise `dst` is private to this build.
@(private)
terrain_clip_build_into :: proc(req: ^Terrain_Clip_Request, dst: ^Terrain_Clip_State, allow_gpu := true) -> bool {
	clip := dst
	cells := req.cells
	cell := req.cell_size
	origin := req.origin
	revision := req.revision
	prev := &req.prev
	has_source := req.source != nil
	if cells <= 0 || !(cell > 0) || (len(req.heights) == 0 && !has_source) do return false
	if len(clip.blocks) == 0 || len(clip.aabb) == 0 || len(clip.chunks) == 0 || len(clip.chunks_alt) == 0 ||
	   len(clip.leaf_keys) == 0 || len(clip.leaf_slots) == 0 {
		return false
	}

	center := terrain_clip_center_cell(origin, cell, req.eye_x, req.eye_z)
	eye_cell_x := (req.eye_x - origin.x) / cell
	eye_cell_z := (req.eye_z - origin.z) / cell
	q := int(TERRAIN_CHUNK_QUADS)
	field_samples := (cells + 1) * (cells + 1)
	chunks_axis := (cells + q - 1) / q
	// A tiled source always uses the quadtree/windowed path: the static uniform
	// grid would need the whole field resident.
	uniform := terrain_clip_use_uniform(cells, has_source)

	// Rolling a level block is only valid when the previous build was the same
	// quadtree over the same revision (its level_center still matches the block
	// layout). Any other transition full-resamples.
	structure_same := prev.valid && !prev.uniform && prev.build_revision == revision &&
		prev.build_view_distance == req.view_distance
	// A surviving leaf's cached AABB stays valid whenever the previous build sampled
	// the same heights, independent of view distance: bounds depend only on the
	// leaf's world cells and the revision.
	bounds_valid := prev.valid && !prev.uniform && prev.build_revision == revision

	clip.valid = false
	clip.build_revision = revision
	clip.build_view_distance = req.view_distance
	clip.build_lod_subdivide = TERRAIN_LOD_SUBDIVIDE_RUNTIME
	clip.build_generation = req.generation
	clip.chunk_count = 0
	clip.center_cell = center
	clip.uniform = uniform
	clip.gpu_build = false
	clip.gpu_windowed = false

	// GPU-driven build: fill the height store and stop; TerrainBuild.comp selects the
	// leaf set from the camera every frame, so there is no CPU traversal, balance or
	// hysteresis. Small worlds keep the full pyramid (uploads once per revision, no
	// per-crossing work). Worlds above the pyramid cap use the windowed store, which is
	// O(1) memory at any size, instead of falling back to the CPU traversal.
	if allow_gpu && !uniform && terrain_gpu_build_enabled() {
		if !has_source && !terrain_gpu_window_enabled() && cells <= TERRAIN_GPU_BUILD_MAX_CELLS &&
		   terrain_pyramid_samples(cells) <= TERRAIN_PYRAMID_SAMPLES_MAX {
			return terrain_clip_build_pyramid(clip, req, cells)
		}
		return terrain_clip_build_windowed(clip, req, cells, eye_cell_x, eye_cell_z)
	}

	// Seed the previous build's leaf set: the traversal uses it for hysteresis and
	// view-ring survival, and (same heights) for cached AABBs. A private target with
	// no reusable previous set must clear its stale index instead.
	if !uniform {
		if prev.valid && !prev.uniform && len(prev.leaf_keys) > 0 {
			if raw_data(prev.leaf_keys) != raw_data(clip.leaf_keys) {
				n := min(int(prev.leaf_key_count), len(clip.leaf_keys))
				mem.copy(raw_data(clip.leaf_keys), raw_data(prev.leaf_keys), n * size_of(Terrain_Leaf_Key))
				clip.leaf_key_count = u32(n)
				terrain_leaf_slots_rebuild(clip)
			}
		} else if raw_data(prev.leaf_keys) != raw_data(clip.leaf_keys) {
			clip.leaf_key_count = 0
			mem.zero_slice(clip.leaf_slots)
		}
	}

	if uniform {
		clip.uniform_samples = u32(field_samples)
		clip.level_count = 1
		clip.level_generation[0] = clip.build_generation
		clip.leaf_key_count = 0
		if len(clip.blocks) < field_samples do return false
		copy(clip.blocks[:field_samples], req.heights)
		width := cells + 1
		for cz in 0 ..< chunks_axis {
			for cx in 0 ..< chunks_axis {
				ox := cx * q
				oz := cz * q
				min_y := f32(1e30)
				max_y := f32(-1e30)
				for lz in oz ..< oz + q + 1 {
					for lx in ox ..< ox + q + 1 {
						h := terrain_clip_height_cell(req.heights, cells, lx, lz)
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
					page        = {0, 0, 0, i32(width)},
					step        = 1,
					segments    = u32(q),
				}
				clip.chunk_count += 1
			}
		}
		clip.valid = clip.chunk_count > 0
		return true
	}

	clip.uniform_samples = 0

	max_level := terrain_clip_max_level_for_cells(cells)
	level_count := max_level + 1
	width := int(TERRAIN_CLIP_WIDTH)

	clip.level_count = u32(level_count)

	view_cells := req.view_distance > 0 ? req.view_distance / cell : 0
	view_margin := view_cells * f32(TERRAIN_VIEW_MARGIN)

	ctx := Terrain_Clip_Build {
		clip       = clip,
		cells      = cells,
		eye_x      = eye_cell_x,
		eye_z      = eye_cell_z,
		view_cells = view_cells,
		view_margin = view_margin,
		q          = q,
		width      = width,
		bounds_valid = bounds_valid,
	}

	// Per-level camera-windowed height blocks. Only the sample indices a chunk
	// reads move with the camera; its world positions come from its own origin and
	// step, so recentring these blocks cannot move the surface.
	terrain_clip_fill_level_blocks(
		clip, req, cells, eye_cell_x, eye_cell_z, structure_same,
		&ctx.block_base, &ctx.block_x0, &ctx.block_z0, &ctx.ring_x, &ctx.ring_z,
	)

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

	// Enforce a restricted quadtree (neighbour LODs differ by at most one) and
	// rebuild the leaf index the weld pass and the next update reuse. Balance
	// amplifies one distance flip into a graded cascade (measured: a cell crossing
	// changes up to 9 chunks with it vs 3 without), so it bounds the weld band at
	// the cost of a larger per-crossing pop; see
	// terrain_cell_crossing_tessellation_delta_bounded.
	terrain_clip_balance(&ctx, max_level)
	clip.valid = clip.valid && clip.chunk_count > 0

	// Seam weld: for every chunk, record which of its four edges abut a *coarser*
	// leaf and that leaf's level. The vertex shader then drops a welded edge's height
	// onto the coarse neighbour's rendered (morphed) edge, so the two stay watertight
	// at every camera distance. The edge step is a pure function of the leaf set, so
	// it only changes when a leaf switches LOD by distance.
	for i in 0 ..< int(clip.chunk_count) {
		c := &clip.chunks[i]
		level := 0
		{
			s := c.step
			for s > 1 {
				s >>= 1
				level += 1
			}
		}
		cx0 := int(c.coord[0])
		cz0 := int(c.coord[1])
		sx := int(c.size[0])
		szz := int(c.size[1])
		// Probe the full edge, not just its midpoint: a partially covered edge would
		// otherwise keep a coarser neighbour undetected and crack at the unwelded
		// part. Only levels strictly above ours are returned (0 = none).
		enx := terrain_clip_edge_neighbour_level(clip, cells, max_level, cx0 - 1, cz0, cx0 - 1, cz0 + szz, level)
		epx := terrain_clip_edge_neighbour_level(clip, cells, max_level, cx0 + sx, cz0, cx0 + sx, cz0 + szz, level)
		enz := terrain_clip_edge_neighbour_level(clip, cells, max_level, cx0, cz0 - 1, cx0 + sx, cz0 - 1, level)
		epz := terrain_clip_edge_neighbour_level(clip, cells, max_level, cx0, cz0 + szz, cx0 + sx, cz0 + szz, level)
		rx := u32(ctx.ring_x[level]) & 0xFFFF
		rz := u32(ctx.ring_z[level]) & 0xFFFF
		c.edges_x = u32(enx) | (u32(epx) << 8) | (rx << 16)
		c.edges_z = u32(enz) | (u32(epz) << 8) | (rz << 16)
		// Perpendicular context of the coarse neighbour across each welded edge, so
		// the vertex shader can reproduce that neighbour's own corner weld.
		meta_x, meta_z: u32
		if enx > 0 {
			neg, pos, nt, pt := terrain_clip_coarse_perp_levels(clip, cells, max_level, 0, cx0, cz0, sx, szz, enx)
			meta_x |= terrain_clip_pack_corner_meta(neg, nt) | (terrain_clip_pack_corner_meta(pos, pt) << 8)
		}
		if epx > 0 {
			neg, pos, nt, pt := terrain_clip_coarse_perp_levels(clip, cells, max_level, 1, cx0, cz0, sx, szz, epx)
			meta_x |= (terrain_clip_pack_corner_meta(neg, nt) | (terrain_clip_pack_corner_meta(pos, pt) << 8)) << 16
		}
		if enz > 0 {
			neg, pos, nt, pt := terrain_clip_coarse_perp_levels(clip, cells, max_level, 2, cx0, cz0, sx, szz, enz)
			meta_z |= terrain_clip_pack_corner_meta(neg, nt) | (terrain_clip_pack_corner_meta(pos, pt) << 8)
		}
		if epz > 0 {
			neg, pos, nt, pt := terrain_clip_coarse_perp_levels(clip, cells, max_level, 3, cx0, cz0, sx, szz, epz)
			meta_z |= (terrain_clip_pack_corner_meta(neg, nt) | (terrain_clip_pack_corner_meta(pos, pt) << 8)) << 16
		}
		c.meta_x = meta_x
		c.meta_z = meta_z
	}

	return clip.valid
}

// ---------------------------------------------------------------------------
//* Background clipmap build

// terrain_clip_worker owns the per-instance build thread. It polls (rebuilds are
// a few per second, so a 1 ms sleep is cheaper and simpler than a condition
// variable) and only touches `clip_build` plus the request snapshot: never
// `clip`, `heights`, or the host-mapped GPU buffers the frame thread reads.
@(private)
terrain_clip_worker :: proc(state: ^Terrain_Mesh_State) {
	context = runtime.default_context()
	for !sync.atomic_load(&state.build_stop) {
		if !sync.atomic_load(&state.build_requested) {
			time.sleep(1 * time.Millisecond)
			continue
		}
		req := state.build_request
		sync.atomic_store(&state.build_requested, false)
		start := time.tick_now()
		sync.mutex_lock(&state.source_lock)
		_ = terrain_clip_build_into(&req, &state.clip_build)
		sync.mutex_unlock(&state.source_lock)
		state.last_build_ns = time.duration_nanoseconds(time.tick_since(start))
		sync.atomic_store(&state.build_done, true)
	}
}

// terrain_clip_build_synced serialises clipmap builds against the weather
// height window sampler, which reads the same tiled source page pool.
@(private)
terrain_clip_build_synced :: proc(
	state: ^Terrain_Mesh_State,
	req: ^Terrain_Clip_Request,
	dst: ^Terrain_Clip_State,
	allow_gpu := true,
) -> bool {
	sync.mutex_lock(&state.source_lock)
	defer sync.mutex_unlock(&state.source_lock)
	return terrain_clip_build_into(req, dst, allow_gpu)
}

// terrain_clip_stop_worker_locked joins the instance's worker. The caller holds
// `state.lock`, so the frame thread cannot request a build while the arrays the
// worker reads are being torn down.
@(private)
terrain_clip_stop_worker_locked :: proc(state: ^Terrain_Mesh_State) {
	if state.build_thread != nil {
		sync.atomic_store(&state.build_stop, true)
		thread.join(state.build_thread)
		thread.destroy(state.build_thread)
		state.build_thread = nil
	}
	sync.atomic_store(&state.build_stop, false)
	sync.atomic_store(&state.build_requested, false)
	sync.atomic_store(&state.build_done, false)
	sync.atomic_store(&state.build_in_flight, false)
}

// terrain_clip_record_dirty_locked appends each level's freshly written physical
// strips to the per-level dirty history. Called after a build becomes visible (a
// worker publish or an inline build) while holding `state.lock`.
@(private)
terrain_clip_record_dirty_locked :: proc(state: ^Terrain_Mesh_State) {
	clip := &state.clip
	if !clip.valid do return
	n := min(int(clip.level_count), int(TERRAIN_CLIP_LEVELS))
	for l in 0 ..< n {
		g := clip.level_generation[l]
		if g == state.dirty_last_gen[l] do continue
		idx := u32(state.dirty_count[l] % u64(TERRAIN_DIRTY_HISTORY))
		state.dirty_history[l][idx] = clip.level_dirty[l]
		state.dirty_last_gen[l] = g
		state.dirty_count[l] += 1
	}
}

// terrain_clip_publish_done_locked swaps in a finished background build.
@(private)
terrain_clip_publish_done_locked :: proc(state: ^Terrain_Mesh_State) {
	if sync.atomic_load(&state.build_done) == false do return
	sync.atomic_store(&state.build_done, false)
	sync.atomic_store(&state.build_in_flight, false)
	state.clip, state.clip_build = state.clip_build, state.clip
	terrain_clip_record_dirty_locked(state)
}

// terrain_clip_request_locked snapshots the instance for a rebuild.
@(private)
terrain_clip_request_locked :: proc(
	state: ^Terrain_Mesh_State, eye_x, eye_z, view_distance: f32,
) {
	state.clip_generation += 1
	state.build_request = Terrain_Clip_Request {
		heights       = state.heights,
		source        = state.source_enabled ? &state.build_source : nil,
		cells         = int(state.cells),
		cell_size     = state.cell_size,
		origin        = state.origin,
		revision      = state.revision,
		eye_x         = eye_x,
		eye_z         = eye_z,
		view_distance = view_distance,
		generation    = state.clip_generation,
		prev          = state.clip,
	}
}

// terrain_clip_service_async advances one instance by a frame: publishes a
// finished build, then requests a new one when the camera cell, view distance or
// height revision changed. The first build (and the no-worker fallback) runs
// inline so the first drawn frame is complete; every camera-driven rebuild runs
// on the worker, which keeps a cell crossing off the frame's critical path.
@(private)
terrain_clip_service_async :: proc(index: int, eye_x, eye_z, view_distance: f32) {
	state := terrain_mesh_state_at(index)
	if state == nil do return
	sync.mutex_lock(&state.lock)
	defer sync.mutex_unlock(&state.lock)

	terrain_clip_publish_done_locked(state)
	if !terrain_clip_state_ready(state) do return

	clip := &state.clip
	center := terrain_clip_center_cell(state.origin, state.cell_size, eye_x, eye_z)
	uniform := terrain_clip_use_uniform(int(state.cells), state.source_enabled)
	if terrain_clip_up_to_date(clip, state.revision, view_distance, center, uniform) do return

	// A build is already running; it will be published and re-checked next frame.
	if sync.atomic_load(&state.build_in_flight) != false do return

	// The first build (and the opt-out path) runs inline so the first drawn frame
	// is complete; camera-driven rebuilds go to the worker.
	if !clip.valid || !terrain_async_build_enabled() {
		terrain_clip_request_locked(state, eye_x, eye_z, view_distance)
		start := time.tick_now()
		_ = terrain_clip_build_synced(state, &state.build_request, clip)
		terrain_clip_record_dirty_locked(state)
		state.last_build_ns = time.duration_nanoseconds(time.tick_since(start))
		return
	}

	if state.build_thread == nil {
		state.build_thread = thread.create_and_start_with_poly_data(
			state,
			terrain_clip_worker,
			name = "BF_GPU.TerrainClip",
		)
		if state.build_thread == nil {
			// No worker available: stay correct by building inline.
			terrain_clip_request_locked(state, eye_x, eye_z, view_distance)
			start := time.tick_now()
			_ = terrain_clip_build_synced(state, &state.build_request, clip)
			terrain_clip_record_dirty_locked(state)
			state.last_build_ns = time.duration_nanoseconds(time.tick_since(start))
			return
		}
	}

	terrain_clip_request_locked(state, eye_x, eye_z, view_distance)
	sync.atomic_store(&state.build_in_flight, true)
	sync.atomic_store(&state.build_requested, true)
}

// terrain_clip_update_at is the synchronous build path (tests and the no-worker
// fallback). Production camera-driven updates go through
// terrain_clip_service_async.
@(private)
terrain_clip_update_at :: proc(index: int, eye_x, eye_z, view_distance: f32) {
	state := terrain_mesh_state_at(index)
	if state == nil do return
	sync.mutex_lock(&state.lock)
	defer sync.mutex_unlock(&state.lock)

	terrain_clip_stop_worker_locked(state)
	if !terrain_clip_state_ready(state) do return

	clip := &state.clip
	center := terrain_clip_center_cell(state.origin, state.cell_size, eye_x, eye_z)
	uniform := terrain_clip_use_uniform(int(state.cells), state.source_enabled)
	if terrain_clip_up_to_date(clip, state.revision, view_distance, center, uniform) do return

	terrain_clip_request_locked(state, eye_x, eye_z, view_distance)
	// Synchronous/test/no-worker path: always the CPU reference build (the GPU build is
	// produced per frame by TerrainBuild.comp at runtime).
	_ = terrain_clip_build_synced(state, &state.build_request, clip, false)
	terrain_clip_record_dirty_locked(state)
}

// terrain_scene_bounds unions the active terrain instances' world extents into
// lo/hi. The editor camera frames scene bounds, and a terrain has no backing
// render model, so without this a new level (or a paged .bmap source) would not
// be framed. Y comes from the published height blocks when available.
terrain_scene_bounds :: proc(lo, hi: ^mth.Vec3, found: ^bool) {
	if lo == nil || hi == nil || found == nil do return
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		state := &TERRAIN_MESHES[i]
		sync.mutex_lock(&state.lock)
		if state.cells > 0 && state.cell_size > 0 {
			span := f32(state.cells) * state.cell_size
			lo.x = min(lo.x, state.origin.x)
			lo.z = min(lo.z, state.origin.z)
			hi.x = max(hi.x, state.origin.x + span)
			hi.z = max(hi.z, state.origin.z + span)
			min_y := state.origin.y
			max_y := state.origin.y
			if clip := &state.clip; clip.valid && clip.chunk_count > 0 {
				n := min(int(clip.chunk_count), len(clip.chunks))
				if n > 0 {
					min_y = clip.chunks[0].min_y
					max_y = clip.chunks[0].max_y
				}
				for j in 0 ..< n {
					min_y = min(min_y, clip.chunks[j].min_y)
					max_y = max(max_y, clip.chunks[j].max_y)
				}
			}
			lo.y = min(lo.y, min_y)
			hi.y = max(hi.y, max_y)
			found^ = true
		}
		sync.mutex_unlock(&state.lock)
	}
}

// Terrain_Debug_Box is one world-space AABB for the CullingBounds overlay.
// `coord` is the chunk's world-cell origin, used to match the GPU candidate
// record (and its Hi-Z visibility) back to this box.
Terrain_Debug_Box :: struct {
	min, max: mth.Vec3,
	coord:    [2]i32,
}

// terrain_square_dist is the planar distance from an eye cell to an axis-aligned
// square (mirrors square_dist in TerrainBuild.comp).
@(private)
terrain_square_dist :: #force_inline proc(eye_x, eye_z, ox, oz, side: f32) -> f32 {
	gx := f32(0)
	if eye_x < ox { gx = ox - eye_x } else if eye_x > ox + side { gx = eye_x - (ox + side) }
	gz := f32(0)
	if eye_z < oz { gz = oz - eye_z } else if eye_z > oz + side { gz = eye_z - (oz + side) }
	return math.sqrt(gx * gx + gz * gz)
}

// terrain_gpu_subdivided mirrors the dithered split predicate in TerrainBuild.comp.
@(private)
terrain_gpu_subdivided :: proc(level, ix, iz: int, eye_x, eye_z, subdivide: f32, base_level := 0) -> bool {
	if level <= base_level do return false
	side := f32(int(TERRAIN_CHUNK_QUADS) << uint(level))
	dist := terrain_square_dist(eye_x, eye_z, f32(ix) * side, f32(iz) * side, side)
	return dist < subdivide * side * terrain_lod_jitter_scale(level, ix, iz)
}

// terrain_gpu_node_is_leaf mirrors node_is_leaf in TerrainBuild.comp.
@(private)
terrain_gpu_node_is_leaf :: proc(
	level, ix, iz: int, eye_x, eye_z, subdivide: f32, max_level: int, base_level := 0,
) -> bool {
	if terrain_gpu_subdivided(level, ix, iz, eye_x, eye_z, subdivide, base_level) do return false
	if level >= max_level do return true
	return terrain_gpu_subdivided(level + 1, ix >> 1, iz >> 1, eye_x, eye_z, subdivide, base_level)
}

// TERRAIN_CHUNK_EDGE_DEFAULT_M is the auto chunk-size target (metres) when the
// project does not set terrain_chunk_cells: small enough that far chunks straddle
// the frustum little, large enough that the far triangle count stays modest.
TERRAIN_CHUNK_EDGE_DEFAULT_M :: f32(256.0)
// Budget (out of TERRAIN_CHUNK_CAP) reserved for the render-chunk grid. The cap is
// raised (chunks made coarser) until this many base chunks fit.
TERRAIN_CHUNK_RING_BUDGET :: 1024
// terrain_chunk_split returns the per-axis sub-chunk split for a leaf at `level`
// under chunk-size cap `cap_level` (32, 16, ... 1 quads per chained topology).
@(private)
terrain_chunk_split :: proc(level, cap_level: int) -> (split, segments: int) {
	split_log := clamp(level - cap_level, 0, 5)
	split = 1 << uint(split_log)
	segments = int(TERRAIN_CHUNK_QUADS) >> uint(split_log)
	return
}

// terrain_chunk_max_level returns the coarsest render-chunk level (its chunk side
// is TERRAIN_CHUNK_QUADS << level cells). Leaves above it are emitted as smaller
// sub-chunks at that level's cap size, so the quadtree keeps its full LOD range
// while every render chunk stays near the requested edge. Picks the finest level
// honouring the requested edge (0 = auto), then raises it until the render-chunk
// grid fits the budget so the chunk set can never overflow TERRAIN_CHUNK_CAP.
terrain_chunk_max_level :: proc(
	cells: int, view_cells, cell_m: f32, requested_cells: u32, max_level: int,
) -> int {
	q := f32(TERRAIN_CHUNK_QUADS)
	target := TERRAIN_CHUNK_EDGE_DEFAULT_M / max(cell_m, 1e-6)
	if requested_cells > 0 do target = f32(requested_cells)
	level := 0
	if target > q {
		level = int(math.floor(math.log2(f64(target / q))))
	}
	level = clamp(level, 0, max_level)
	// Raise the level (coarser chunks) until the coarsest ring's base cell grid
	// fits the budget. `span` is the world extent actually covered (view-limited).
	span := f32(cells)
	if view_cells > 0 {
		limited := 2.0 * view_cells * 1.1
		if limited < span do span = limited
	}
	for level < max_level {
		side := q * f32(int(1) << uint(level))
		n := f32(math.ceil(f64(span / side)))
		if n * n <= f32(TERRAIN_CHUNK_RING_BUDGET) do break
		level += 1
	}
	return level
}

// terrain_gpu_leaf_aabb reconstructs one GPU-built leaf's cull AABB from the
// published height store. It matches the tight cache entry TerrainBuild.comp reads
// (windowed blocks use gpu_block_x0/z0; the full pyramid uses origin 0 and the
// per-level width).
@(private)
terrain_gpu_leaf_aabb :: proc(clip: ^Terrain_Clip_State, level, ix, iz: int) -> (min_y, max_y: f32) {
	q := int(TERRAIN_CHUNK_QUADS)
	step := 1 << uint(level)
	side := q << uint(level)
	ox := ix * side
	oz := iz * side
	width := int(clip.gpu_width[level])
	if width <= q do return 0, 0
	bx, bz := 0, 0
	if clip.gpu_windowed {
		bx = int(clip.gpu_block_x0[level])
		bz = int(clip.gpu_block_z0[level])
	}
	ring_x := int(clip.level_ring_x[level])
	ring_z := int(clip.level_ring_z[level])
	base := int(clip.gpu_offset[level])
	return terrain_aabb_scan_block(
		clip.blocks, width, step, base, bx, bz, ring_x, ring_z, ox, oz, q,
	)
}

// terrain_gpu_leaf_level_at_cell mirrors leaf_level_at in TerrainBuild.comp.
@(private)
terrain_gpu_leaf_level_at_cell :: proc(
	cells, max_level: int, subdivide: f32, base_level: int,
	eye_x, eye_z: f32, cx, cz: int,
) -> int {
	if cx < 0 || cz < 0 || cx >= cells || cz >= cells do return -1
	for l in 0 ..= max_level {
		sz := int(TERRAIN_CHUNK_QUADS) << uint(l)
		if terrain_gpu_node_is_leaf(l, cx / sz, cz / sz, eye_x, eye_z, subdivide, max_level, base_level) do return l
	}
	return -1
}

// terrain_gpu_edge_neighbour_level mirrors edge_neighbour_level in TerrainBuild.comp.
@(private)
terrain_gpu_edge_neighbour_level :: proc(
	cells, max_level: int, subdivide: f32, base_level: int,
	eye_x, eye_z: f32, x0, z0, x1, z1, own_level: int,
) -> int {
	best := 0
	for k in 0 ..< 8 {
		t16 := 2 * k + 1
		cx := x0 + (x1 - x0) * t16 / 16
		cz := z0 + (z1 - z0) * t16 / 16
		nl := terrain_gpu_leaf_level_at_cell(cells, max_level, subdivide, base_level, eye_x, eye_z, cx, cz)
		if nl > own_level && nl > best do best = nl
	}
	return best
}

// terrain_gpu_subchunk_aabb scans one split sub-chunk's tight height range from
// the full-pyramid level grid, matching TerrainBuild.comp's sub-chunk scan.
@(private)
terrain_gpu_subchunk_aabb :: proc(
	clip: ^Terrain_Clip_State, level, ox, oz, segments, margin: int,
) -> (min_y, max_y: f32) {
	step := 1 << uint(level)
	width := int(clip.gpu_width[level])
	base := int(clip.gpu_offset[level])
	if width <= 0 || base < 0 || base + width * width > len(clip.blocks) do return 0, 0
	qx := ox / step
	qz := oz / step
	min_y = f32(1e30)
	max_y = f32(-1e30)
	for dz in -margin ..= segments + margin {
		z := clamp(qz + dz, 0, width - 1)
		row := base + z * width
		for dx in -margin ..= segments + margin {
			x := clamp(qx + dx, 0, width - 1)
			h := clip.blocks[row + x]
			min_y = min(min_y, h)
			max_y = max(max_y, h)
		}
	}
	return
}

// terrain_debug_collect_chunks fills `out` with the terrain instance's visible
// chunk AABBs for the CullingBounds debug view. The GPU build keeps no CPU chunk
// descriptors, so for it the stateless leaf predicate is re-run here over the
// same dispatch range TerrainBuild.comp visits; the CPU/uniform path copies the
// already-built chunk descriptors (strided when they exceed the buffer). The
// caller must not hold `state.lock`.
terrain_debug_collect_chunks :: proc(state: ^Terrain_Mesh_State, eye_x, eye_z: f32, out: []Terrain_Debug_Box) -> int {
	if state == nil || len(out) == 0 do return 0
	sync.mutex_lock(&state.lock)
	defer sync.mutex_unlock(&state.lock)
	clip := &state.clip
	if !clip.valid do return 0
	cell := state.cell_size
	origin := state.origin
	if !(cell > 0) do return 0
	// The authored world rectangle the cull and the fragment shader both clip to
	// (worldMin/Max in TerrainCull.comp). Matching it here keeps the overlay's box
	// extents, and so its frustum state, identical to what is actually drawn and tested.
	cells := int(state.cells)
	world_x0 := origin.x
	world_z0 := origin.z
	world_x1 := origin.x + f32(cells) * cell
	world_z1 := origin.z + f32(cells) * cell

	n := 0
	if clip.gpu_build {
		max_level := int(clip.gpu_max_level)
		subdivide := TERRAIN_LOD_SUBDIVIDE_RUNTIME
		eye_cell_x := (eye_x - origin.x) / cell
		eye_cell_z := (eye_z - origin.z) / cell
		view_cells := clip.build_view_distance > 0 ? clip.build_view_distance / cell : 0
		base_level := min(int(TERRAIN_LOD_BASE_LEVEL_RUNTIME), max_level)
		cap_level := clip.gpu_windowed ? max_level : terrain_chunk_max_level(cells, view_cells, cell, TERRAIN_CHUNK_CELLS_RUNTIME, max_level)
		for l in base_level ..= max_level {
			node_x0, node_z0, sub, _ := terrain_gpu_node_range(cells, l, subdivide, view_cells, eye_cell_x, eye_cell_z)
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
					if !terrain_gpu_node_is_leaf(l, ix, iz, eye_cell_x, eye_cell_z, subdivide, max_level, base_level) do continue
					if view_cells > 0 && terrain_square_dist(eye_cell_x, eye_cell_z, f32(ox), f32(oz), f32(side)) > view_cells * 1.1 do continue
					enx, epx, enz, epz: int
					if split > 1 {
						enx = terrain_gpu_edge_neighbour_level(cells, max_level, subdivide, base_level, eye_cell_x, eye_cell_z, ox - 1, oz, ox - 1, oz + side, l)
						epx = terrain_gpu_edge_neighbour_level(cells, max_level, subdivide, base_level, eye_cell_x, eye_cell_z, ox + side, oz, ox + side, oz + side, l)
						enz = terrain_gpu_edge_neighbour_level(cells, max_level, subdivide, base_level, eye_cell_x, eye_cell_z, ox, oz - 1, ox + side, oz - 1, l)
						epz = terrain_gpu_edge_neighbour_level(cells, max_level, subdivide, base_level, eye_cell_x, eye_cell_z, ox, oz + side, ox + side, oz + side, l)
					}
					for sz_i in 0 ..< split {
						for sx_i in 0 ..< split {
							sox := ox + sx_i * sub_side
							soz := oz + sz_i * sub_side
							if sox >= cells || soz >= cells do continue
							if n >= len(out) do return n
							mn, mx: f32
							if split == 1 {
								mn, mx = terrain_gpu_leaf_aabb(clip, l, ix, iz)
							} else {
								welded := (sx_i == 0 && enx != 0) || (sx_i == split - 1 && epx != 0) ||
									(sz_i == 0 && enz != 0) || (sz_i == split - 1 && epz != 0)
								margin := welded ? TERRAIN_MORPH_SCAN_MARGIN : 2
								mn, mx = terrain_gpu_subchunk_aabb(clip, l, sox, soz, segments, margin)
							}
							x0 := max(origin.x + f32(sox) * cell, world_x0)
							z0 := max(origin.z + f32(soz) * cell, world_z0)
							x1 := min(origin.x + f32(sox + sub_side) * cell, world_x1)
							z1 := min(origin.z + f32(soz + sub_side) * cell, world_z1)
							if x0 >= x1 || z0 >= z1 do continue
							out[n] = Terrain_Debug_Box {
								min   = {x0, mn, z0},
								max   = {x1, mx, z1},
								coord = {i32(sox), i32(soz)},
							}
							n += 1
						}
					}
				}
			}
		}
		return n
	}

	nchunks := min(int(clip.chunk_count), int(TERRAIN_CHUNK_CAP))
	if nchunks <= 0 do return 0
	stride := max(1, (nchunks + len(out) - 1) / len(out))
	for ci := 0; ci < nchunks; ci += stride {
		if n >= len(out) do break
		chunk := &clip.chunks[ci]
		x0 := max(origin.x + f32(chunk.coord[0]) * cell, world_x0)
		z0 := max(origin.z + f32(chunk.coord[1]) * cell, world_z0)
		x1 := min(origin.x + f32(chunk.coord[0] + i32(chunk.size[0])) * cell, world_x1)
		z1 := min(origin.z + f32(chunk.coord[1] + i32(chunk.size[1])) * cell, world_z1)
		if x0 >= x1 || z0 >= z1 do continue
		out[n] = Terrain_Debug_Box {
			min = {x0, chunk.min_y, z0},
			max = {x1, chunk.max_y, z1},
			coord = chunk.coord,
		}
		n += 1
	}
	return n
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
		if state.source_enabled {
			total_bytes += u64(state.source_pool.samples_per_page) * u64(size_of(f32)) * u64(TERRAIN_SOURCE_PAGE_CAP)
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
// terrain_upload_block_rect copies one physical strip of a ring block into the
// mapped GPU slice. Full-width rows are contiguous; a wrapped band is a set of
// short row spans, which is cheap compared with the whole block.
@(private)
terrain_upload_block_rect :: proc(dst: rawptr, src: [^]f32, width: int, r: Terrain_Block_Rect) {
	w := int(r.x1 - r.x0)
	if w <= 0 || r.y1 <= r.y0 do return
	for y in int(r.y0) ..< int(r.y1) {
		i := y * width + int(r.x0)
		mem.copy(rawptr(uintptr(dst) + uintptr(i * size_of(f32))), rawptr(&src[i]), w * size_of(f32))
	}
}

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
	if !clip.valid do return 0, true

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
			BF_GPU_STATE.vulkan.allocator,
			st.terrain_index_buffers[slot].allocation,
			0,
			vk.DeviceSize(u64(n) * u64(size_of(u32))),
		)
	}

	// Chunks change whenever the build changes (quadtree leaf set or uniform grid),
	// so they are gated on the whole-build generation. The height field is gated
	// separately: a uniform build uploads the whole field once, while the quadtree
	// uploads one camera-windowed block per level.
	if !clip.gpu_build && st.terrain_slot_clip_generation[slot][index] != clip.build_generation {
		dst_chunks := cast([^]Terrain_Cull_Chunk)rawptr(uintptr(st.terrain_chunk_mapped[slot]) + uintptr(chunk_offset))
		nc := min(int(clip.chunk_count), int(TERRAIN_CHUNK_CAP))
		mem.copy(rawptr(dst_chunks), rawptr(raw_data(clip.chunks)), nc * size_of(Terrain_Cull_Chunk))
		_ = vma.FlushAllocation(
			BF_GPU_STATE.vulkan.allocator,
			st.terrain_chunk_buffers[slot].allocation,
			chunk_offset,
			vk.DeviceSize(u64(nc) * u64(size_of(Terrain_Cull_Chunk))),
		)
		st.terrain_slot_clip_generation[slot][index] = clip.build_generation
	}

	if clip.gpu_build && !clip.gpu_windowed {
		// Full per-level pyramid, uploaded once per revision (TerrainBuild.comp and the
		// vertex shader sample it by level base/width from the chunk/node page).
		if st.terrain_slot_level_generation[slot][index][0] != clip.gpu_generation {
			n := int(min(clip.gpu_samples, u32(len(clip.blocks))))
			bytes := vk.DeviceSize(u64(n) * u64(size_of(f32)))
			dst_heights := cast([^]f32)rawptr(uintptr(st.terrain_height_mapped[slot]) + uintptr(height_offset))
			mem.copy(rawptr(dst_heights), rawptr(raw_data(clip.blocks)), int(bytes))
			_ = vma.FlushAllocation(
				BF_GPU_STATE.vulkan.allocator,
				st.terrain_height_buffers[slot].allocation,
				height_offset,
				bytes,
			)
			if len(clip.aabb) > 0 {
				aabb_offset := height_offset + vk.DeviceSize(u64(TERRAIN_AABB_BASE) * u64(size_of(f32)))
				aabb_bytes := vk.DeviceSize(u64(len(clip.aabb)) * u64(size_of(f32)))
				dst_aabb := rawptr(uintptr(st.terrain_height_mapped[slot]) + uintptr(aabb_offset))
				mem.copy(dst_aabb, rawptr(raw_data(clip.aabb)), int(aabb_bytes))
				_ = vma.FlushAllocation(
					BF_GPU_STATE.vulkan.allocator,
					st.terrain_height_buffers[slot].allocation,
					aabb_offset,
					aabb_bytes,
				)
			}
			st.terrain_slot_level_generation[slot][index][0] = clip.gpu_generation
		}
	} else if clip.uniform {
		// Static full-resolution field: one contiguous block at the instance's height
		// base, sampled by absolute world cell (page = {0, 0, 0, cells+1}).
		if st.terrain_slot_level_generation[slot][index][0] != clip.level_generation[0] {
			n := int(min(clip.uniform_samples, u32(len(clip.blocks))))
			bytes := vk.DeviceSize(u64(n) * u64(size_of(f32)))
			dst_heights := cast([^]f32)rawptr(uintptr(st.terrain_height_mapped[slot]) + uintptr(height_offset))
			mem.copy(rawptr(dst_heights), rawptr(raw_data(clip.blocks)), int(bytes))
			_ = vma.FlushAllocation(
				BF_GPU_STATE.vulkan.allocator,
				st.terrain_height_buffers[slot].allocation,
				height_offset,
				bytes,
			)
			st.terrain_slot_level_generation[slot][index][0] = clip.level_generation[0]
		}
	} else {
		block_bytes := vk.DeviceSize(u64(TERRAIN_CLIP_SAMPLES) * u64(size_of(f32)))
		width := int(TERRAIN_CLIP_WIDTH)
		for l in 0 ..< int(clip.level_count) {
			cur := state.dirty_count[l]
			synced := TERRAIN_SLOT_DIRTY_SEQ[slot][index][l]
			if synced == cur do continue
			block_offset := height_offset + vk.DeviceSize(u64(l)) * block_bytes
			dst_heights := cast([^]f32)rawptr(uintptr(st.terrain_height_mapped[slot]) + uintptr(block_offset))
			src_heights := cast([^]f32)&clip.blocks[l * int(TERRAIN_CLIP_SAMPLES)]

			full := synced > cur || cur - synced > u64(TERRAIN_DIRTY_HISTORY)
			if !full {
				for s in synced ..< cur {
					e := &state.dirty_history[l][u32(s % u64(TERRAIN_DIRTY_HISTORY))]
					if e.full {
						full = true
						break
					}
				}
			}
			if full {
				mem.copy(rawptr(dst_heights), rawptr(src_heights), int(block_bytes))
			} else {
				// Catch up by copying only the strips this slot missed. Redundant rects
				// (a corner or a strip already superseded) just rewrite the same bytes.
				for s in synced ..< cur {
					e := &state.dirty_history[l][u32(s % u64(TERRAIN_DIRTY_HISTORY))]
					for r in e.rects[:int(e.count)] {
						terrain_upload_block_rect(rawptr(dst_heights), src_heights, width, r)
					}
				}
			}
			_ = vma.FlushAllocation(
				BF_GPU_STATE.vulkan.allocator,
				st.terrain_height_buffers[slot].allocation,
				block_offset,
				block_bytes,
			)
			if len(clip.aabb) >= (l + 1) * TERRAIN_AABB_LEVEL_FLOATS {
				aabb_src := &clip.aabb[l * TERRAIN_AABB_LEVEL_FLOATS]
				aabb_offset := height_offset + vk.DeviceSize(
					u64(TERRAIN_AABB_BASE + l * TERRAIN_AABB_LEVEL_FLOATS) * u64(size_of(f32)),
				)
				aabb_bytes := vk.DeviceSize(u64(TERRAIN_AABB_LEVEL_FLOATS) * u64(size_of(f32)))
				dst_aabb := rawptr(uintptr(st.terrain_height_mapped[slot]) + uintptr(aabb_offset))
				mem.copy(dst_aabb, rawptr(aabb_src), int(aabb_bytes))
				_ = vma.FlushAllocation(
					BF_GPU_STATE.vulkan.allocator,
					st.terrain_height_buffers[slot].allocation,
					aabb_offset,
					aabb_bytes,
				)
			}
			TERRAIN_SLOT_DIRTY_SEQ[slot][index][l] = cur
			st.terrain_slot_level_generation[slot][index][l] = clip.level_generation[l]
		}
	}

	new_root := Terrain_Root{}
	new_root.heights = u64(st.terrain_height_buffers[slot].device_address) + u64(height_offset)
	new_root.nodes = u64(st.terrain_node_buffers[slot].device_address) +
		u64(terrain_instance_offset(TERRAIN_NODE_BYTES, index))
	new_root.mesh = {state.origin.x, state.origin.z, state.cell_size, f32(TERRAIN_CLIP_WIDTH)}
	// A static uniform world has no coarser LOD to morph to, so disable the geomorph
	// there (0 = off); the quadtree path eases toward the parent by the live ratio.
	new_root.lod = {
		clip.uniform ? 0 : TERRAIN_LOD_SUBDIVIDE_RUNTIME,
		f32(min(int(TERRAIN_LOD_BASE_LEVEL_RUNTIME), int(clip.gpu_max_level))),
		f32(clip.gpu_max_level),
		f32(state.cells),
	}
	new_root.lod2 = {
		clip.gpu_build && !clip.uniform ? TERRAIN_LOD_DITHER : 0,
		clip.gpu_build && !clip.uniform ? 1 : 0,
	}
	span := f32(state.cells) * state.cell_size
	new_root.bounds = {
		state.origin.x,
		state.origin.z,
		state.origin.x + span,
		state.origin.z + span,
	}
	// Each region owns its micro-decal layers; the splat layer stays on the
	// active region (instance 0).
	terrain_decals_upload_slot(slot, &new_root, index)
	if index == 0 {
		terrain_splat_upload_slot(slot, &new_root)
	} else {
		new_root.splat = 0
		new_root.splat_info = {0, 0, 0, 0}
		new_root.splat_params = {0, 0, 0, 0}
	}
	// Only the static prefix is rewritten when the clipmap/decal/splat inputs
	// change. The trailing per-frame lighting/shadow block is written once per
	// frame by terrain_mesh_update_frame_roots.
	static_bytes := int(offset_of(Terrain_Root, lighting))
	h := fnv1a_init()
	prefix := mem.byte_slice(&new_root, static_bytes)
	for b in prefix {
		h = (h ~ u64(b)) * 1099511628211
	}
	if st.terrain_slot_root_hash[slot][index] != h {
		st.terrain_slot_root_hash[slot][index] = h
		root := cast(^Terrain_Root)rawptr(uintptr(st.terrain_root_mapped[slot]) + uintptr(root_offset))
		mem.copy(rawptr(root), &new_root, static_bytes)
		_ = vma.FlushAllocation(
			BF_GPU_STATE.vulkan.allocator,
			st.terrain_root_buffers[slot].allocation,
			root_offset,
			vk.DeviceSize(static_bytes),
		)
		// The depth prepass draws the same surface but reads the prepass cull's own node
		// array, so it needs a root header whose `nodes` points at that set.
		if st.terrain_prepass_root_mapped[slot] != nil &&
		   st.terrain_prepass_node_buffers[slot].buffer != {} {
			prepass_root := cast(^Terrain_Root)rawptr(
				uintptr(st.terrain_prepass_root_mapped[slot]) + uintptr(root_offset),
			)
			mem.copy(rawptr(prepass_root), &new_root, static_bytes)
			prepass_root.nodes = u64(st.terrain_prepass_node_buffers[slot].device_address) +
				u64(terrain_instance_offset(TERRAIN_NODE_BYTES, index))
			_ = vma.FlushAllocation(
				BF_GPU_STATE.vulkan.allocator,
				st.terrain_prepass_root_buffers[slot].allocation,
				root_offset,
				vk.DeviceSize(static_bytes),
			)
		}
	}
	if clip.gpu_build do return u32(TERRAIN_CHUNK_CAP), true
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
	lod_subdivide: f32,  // quadtree subdivide ratio; <= 0 falls back to the constant
	base_level:    u32,  // finest LOD level to emit; 0 = full resolution
	chunk_cells:   u32,  // max render-chunk world size in cells; 0 = auto
}

// Node lookup uses the indirect command's firstInstance (gl_InstanceIndex), so
// non-zero firstInstance must be supported by indirect draws. Almost all
// hardware has it; warn once and skip terrain if not.
@(private)
TERRAIN_FIRST_INSTANCE_WARNED: bool

// terrain_runtime_config snapshots the current runtime terrain policy. The clipmap
// uses the quality off-switch, the view distance, the authored subdivide ratio and
// the preset's LOD level bias.
terrain_runtime_config :: proc(settings: ^GPU_Runtime_Settings) -> Terrain_Runtime_Config {
	if settings == nil do return {}
	// The windowed height blocks are sized for TERRAIN_LOD_SUBDIVIDE_MAX; clamping
	// here keeps a project/editor value from selecting leaves outside the window.
	sub := settings.terrain_lod_subdivide > 0 ? settings.terrain_lod_subdivide : TERRAIN_LOD_SUBDIVIDE
	// A negative preset bias coarsens one/two LOD levels (a level is a factor of
	// two in distance, so it scales the subdivide ratio directly).
	if settings.terrain_lod_bias != 0 {
		sub *= f32(math.pow(2.0, f64(settings.terrain_lod_bias)))
	}
	lod := clamp(sub, 0.01, TERRAIN_LOD_SUBDIVIDE_MAX)
	return Terrain_Runtime_Config {
		hidden        = settings.terrain_quality == u8(Core.Terrain_Quality.Off),
		view_distance = settings.terrain_view_distance,
		lod_subdivide = lod,
		base_level    = Core.terrain_lod_base_level(lod),
		chunk_cells   = settings.terrain_chunk_cells,
	}
}

// terrain_mesh_bind_pipeline selects the prototype / wireframe / generated
// surface pipeline. Returns the runtime layout, or false when no surface
// pipeline is available.
@(private)
terrain_mesh_bind_pipeline :: proc(cmd: vk.CommandBuffer, slot: int, debug_code: u32, use_prepared_depth: bool = false) -> (layout: vk.PipelineLayout, ok: bool) {
	st := &DEBUG_STATE
	use_wireframe := debug_code == 1 && st.terrain_wireframe_pipeline != nil
	use_generated := !use_wireframe && st.terrain_generated && st.terrain_generated_pipeline != nil
	active := st.terrain_pipeline
	if use_wireframe {
		active = st.terrain_wireframe_pipeline
	} else if use_generated {
		if use_prepared_depth && st.terrain_generated_early_pipeline != nil {
			active = st.terrain_generated_early_pipeline
		} else {
			active = st.terrain_generated_pipeline
		}
	} else if use_prepared_depth && st.terrain_early_pipeline != nil {
		active = st.terrain_early_pipeline
	}
	if active == nil do return {}, false

	pipeline, pipeline_layout := vulkan_pipeline_vk(active)
	if pipeline == {} || pipeline_layout == {} do return {}, false
	vulkan_cmd_bind_graphics(cmd, pipeline)
	// Every surface pipeline now carries the shared bindless layout for
	// textured decals; wireframe and generated share the same layout.
	vulkan_descriptor_bind_sets(cmd, .GRAPHICS, pipeline_layout, 0, 3, slot)
	return pipeline_layout, true
}

// terrain_mesh_prepare_frame builds every active instance's camera-centred
// clipmap, uploads the changed blocks/chunks to each frame-slot slice and
// publishes the per-instance level counts. The cull itself runs on the GPU in the
// culling pass (terrain_mesh_record_gpu_cull).
terrain_mesh_prepare_frame :: proc() {
	st := &DEBUG_STATE
	slot := int(BF_GPU_STATE.vulkan.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		st.terrain_slot_draw_count[slot][i] = 0
		st.terrain_slot_chunk_count[slot][i] = 0
		st.terrain_slot_hzb_compacted[slot][i] = false
		st.terrain_slot_upload_ok[slot][i] = false
		st.terrain_slot_cull_built[slot][i] = false
		st.terrain_slot_build_done[slot][i] = false
	}
	terrain_test_scaffold()
	if !terrain_mesh_active() do return
	if st.terrain_root_mapped[slot] == nil do return

	gpu := &BF_GPU_STATE.module.gpu
	if terrain_sweep_enabled() do terrain_sweep_camera(gpu)
	cfg := terrain_runtime_config(&gpu.settings)
	if cfg.hidden do return
	// Publish the live LOD ratio and base level; a value change makes
	// terrain_clip_up_to_date rebuild. Set before the per-instance build loop so the
	// worker reads it.
	TERRAIN_LOD_SUBDIVIDE_RUNTIME = cfg.lod_subdivide
	TERRAIN_LOD_BASE_LEVEL_RUNTIME = cfg.base_level
	TERRAIN_CHUNK_CELLS_RUNTIME = cfg.chunk_cells
	if !BF_GPU_STATE.vulkan.draw_indirect_first_instance_available {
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
		active := state.cells > 0 && (len(state.heights) > 0 || state.source_enabled)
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
		terrain_clip_service_async(i, ix, iz, cfg.view_distance)
		probe := terrain_probe_enabled()
		upload_start := time.tick_now()
		nchunks, upload_ok := terrain_mesh_upload_slot_at(i, slot)
		upload_ns_i64 := time.duration_nanoseconds(time.tick_since(upload_start))
		{
			state_diag := &TERRAIN_MESHES[i]
			sync.mutex_lock(&state_diag.lock)
			build_ns := state_diag.last_build_ns
			sync.mutex_unlock(&state_diag.lock)
			diag_record_terrain(
				BF_GPU_STATE.module.frame_ctx.frame_idx,
				u64(build_ns > 0 ? build_ns : 0),
				u64(upload_ns_i64 > 0 ? upload_ns_i64 : 0),
				nchunks,
			)
		}
		if probe {
			upload_ns := upload_ns_i64
			if !TERRAIN_PROBE_ONCE {
				TERRAIN_PROBE_ONCE = true
				state_diag := &TERRAIN_MESHES[i]
				sync.mutex_lock(&state_diag.lock)
				cells := int(state_diag.cells)
				csize := state_diag.cell_size
				uniform := state_diag.clip.uniform
				levels := state_diag.clip.level_count
				chunk_cap := TERRAIN_CHUNK_CAP
				sync.mutex_unlock(&state_diag.lock)
				cell_x := int((ix - origin.x) / csize)
				cell_z := int((iz - origin.z) / csize)
				fmt.printfln("[BF_GPU/TERRAIN] probe ON inst %d frame %d chunks=%d ok=%v cells=%d cell=%.2f uniform=%v levels=%d cap=%d eye_cell=(%d,%d) view=%.1f",
					i, BF_GPU_STATE.module.frame_ctx.frame_idx, nchunks, upload_ok, cells, csize, uniform, levels, chunk_cap, cell_x, cell_z, cfg.view_distance)
			}
			prev := TERRAIN_PROBE_LAST_CHUNKS[i]
			if nchunks != prev || !upload_ok {
				state_probe := &TERRAIN_MESHES[i]
				sync.mutex_lock(&state_probe.lock)
				build_ns := state_probe.last_build_ns
				gen := state_probe.clip.build_generation
				sync.mutex_unlock(&state_probe.lock)
				fmt.printfln(
					"[BF_GPU/TERRAIN] inst %d frame %d slot %d chunks %d->%d gen %d build=%.2fms upload=%.3fms ok=%v",
					i, BF_GPU_STATE.module.frame_ctx.frame_idx, slot, prev, nchunks, gen,
					f64(build_ns) / 1.0e6, f64(upload_ns) / 1.0e6, upload_ok,
				)
				if nchunks == 0 && upload_ok {
					fmt.printfln("[BF_GPU/TERRAIN] inst %d published 0 chunks while active - terrain missing this frame", i)
				}
				TERRAIN_PROBE_LAST_CHUNKS[i] = nchunks
			}
		}
		if probe && (BF_GPU_STATE.module.frame_ctx.frame_idx % 60) == 0 {
			csz := f32(0)
			sync.mutex_lock(&state.lock)
			csz = state.cell_size
			sync.mutex_unlock(&state.lock)
			ecx := 0
			ecz := 0
			if csz > 0 {
				ecx = int((ix - origin.x) / csz)
				ecz = int((iz - origin.z) / csz)
			}
			fmt.printfln("[BF_GPU/TERRAIN] tick frame %d eye_cell=(%d,%d) chunks=%d ok=%v | cull cand=%d visible=%d culled=%d hiz=%d", BF_GPU_STATE.module.frame_ctx.frame_idx, ecx, ecz, nchunks, upload_ok,
				BF_GPU_STATE.module.gpu.frame_culling.terrain_candidates,
				BF_GPU_STATE.module.gpu.frame_culling.terrain_visible,
				BF_GPU_STATE.module.gpu.frame_culling.terrain_culled,
				BF_GPU_STATE.module.gpu.frame_culling.terrain_hiz_culled)
		}
		if !upload_ok do continue
		st.terrain_slot_upload_ok[slot][i] = true
		st.terrain_slot_draw_count[slot][i] = nchunks
		st.terrain_slot_chunk_count[slot][i] = nchunks
	}
}

// terrain_prepass_cull_outputs_ready reports whether the depth prepass has its
// own cull output set. When allocation failed, both the prepass cull and the
// prepass draw fall back to the shade set (the old aliasing behaviour).
@(private)
terrain_prepass_cull_outputs_ready :: proc(slot: int) -> bool {
	st := &DEBUG_STATE
	return st.terrain_prepass_args_buffers[slot].buffer != {} &&
		st.terrain_prepass_node_buffers[slot].buffer != {} &&
		st.terrain_prepass_bounds_buffers[slot].buffer != {} &&
		st.terrain_prepass_candidate_count_buffers[slot].buffer != {} &&
		st.terrain_prepass_root_mapped[slot] != nil
}

// terrain_gpu_node_range bounds one level's TerrainBuild dispatch to the leaf
// band: a level-L leaf's node lies within ~2.7*axis cells of the eye
// (parent-subdivided reach), so anything farther is a coarser level's leaf. This
// keeps the per-frame dispatch O(1) regardless of world size instead of visiting
// every world node at every level. The node is also culled beyond the view
// distance, so clamp the box to that too. Shared by the GPU build and the
// CullingBounds debug overlay so both visit the same nodes.
@(private)
terrain_gpu_node_range :: proc(
	cells, level: int, subdivide, view_cells, eye_cell_x, eye_cell_z: f32,
) -> (node_x0, node_z0, sub, full_axis: int) {
	axis := int(TERRAIN_CHUNK_QUADS) << uint(level)
	full_axis = max((cells + axis - 1) / axis, 1)
	// A leaf's node square is at most the parent split distance
	// (subdivide*2*side*jitter_scale <= subdivide*2*side*(1+dither)) plus the
	// child-to-parent offset (< side*sqrt2). One extra node of padding is added by
	// the range below, so a coarse bound is safe here.
	reach := (2.0 * subdivide * (1.0 + TERRAIN_LOD_DITHER) + 2.5) * f32(axis)
	if view_cells > 0 {
		if lim := view_cells * 1.1 + f32(axis); lim < reach do reach = lim
	}
	// Exact node range covering every node whose square is within `reach` of the
	// eye, padded by one on each side to absorb rounding. Emitting a few extra
	// nodes is harmless (they fail the leaf predicate); missing one is a hole.
	nx0 := clamp(int(math.floor(f64((eye_cell_x - reach) / f32(axis)))) - 1, 0, full_axis - 1)
	nx1 := clamp(int(math.floor(f64((eye_cell_x + reach) / f32(axis)))) + 1, 0, full_axis - 1)
	nz0 := clamp(int(math.floor(f64((eye_cell_z - reach) / f32(axis)))) - 1, 0, full_axis - 1)
	nz1 := clamp(int(math.floor(f64((eye_cell_z + reach) / f32(axis)))) + 1, 0, full_axis - 1)
	return nx0, nz0, max(max(nx1 - nx0, nz1 - nz0) + 1, 1), full_axis
}

// terrain_mesh_record_gpu_build dispatches TerrainBuild.comp for one level per call
// site (once per frame per instance) to fill that instance's chunk-descriptor buffer
// and leaf count from the per-level height pyramid, using the same live camera and LOD
// knobs the vertex shader will use. The existing TerrainCull.comp then consumes the
// emitted descriptors. No CPU leaf traversal or per-crossing upload happens.
@(private)
terrain_mesh_record_gpu_build :: proc(
	cmd: vk.CommandBuffer,
	slot, i: int,
	eye_x, eye_z, view_distance, subdivide: f32,
	requested_base: u32,
	requested_chunk_cells: u32,
) -> bool {
	st := &DEBUG_STATE
	state := terrain_mesh_state_at(i)
	if state == nil do return false

	count_buf := st.terrain_build_count_buffers[slot]
	chunk_buf := st.terrain_chunk_buffers[slot]
	height_buf := st.terrain_height_buffers[slot]
	if count_buf.buffer == {} || chunk_buf.buffer == {} || height_buf.buffer == {} do return false

	sync.mutex_lock(&state.lock)
	gpu_build := state.clip.gpu_build
	windowed := state.clip.gpu_windowed
	origin := state.origin
	cell := state.cell_size
	cells := int(state.cells)
	max_level := int(state.clip.gpu_max_level)
	index_count := state.clip.index_count
	offsets := state.clip.gpu_offset
	widths := state.clip.gpu_width
	block_x0 := state.clip.gpu_block_x0
	block_z0 := state.clip.gpu_block_z0
	block_ring_x := state.clip.level_ring_x
	block_ring_z := state.clip.level_ring_z
	sync.mutex_unlock(&state.lock)
	if !gpu_build || cells <= 0 || cell <= 0 do return false

	count_off := terrain_instance_offset(vk.DeviceSize(size_of(u32)), i)
	// Reset the leaf count (transfer op, so no thread races the reset).
	vulkan_cmd_fill_buffer(cmd, count_buf.buffer, count_off, 4, 0)
	indirect_count_barrier(cmd, {.TRANSFER}, {.TRANSFER_WRITE}, {.COMPUTE_SHADER}, {.SHADER_READ, .SHADER_WRITE})

	height_base := u64(height_buf.device_address) + u64(terrain_instance_offset(TERRAIN_HEIGHT_BYTES, i))
	chunk_base := u64(chunk_buf.device_address) + u64(terrain_instance_offset(TERRAIN_CHUNK_DESC_BYTES, i))
	count_base := u64(count_buf.device_address) + u64(count_off)
	eye_cell_x := (eye_x - origin.x) / cell
	eye_cell_z := (eye_z - origin.z) / cell
	view_cells := f32(0)
	if view_distance > 0 do view_cells = view_distance / cell

	base_level := min(int(requested_base), max_level)
	// Chunk-size cap: leaves coarser than max_chunk_level are emitted as split x
	// split sub-chunks of that cap size, so the full quadtree LOD range stays
	// available while every render chunk is small enough to cull tightly.
	max_chunk_level := windowed ? max_level : terrain_chunk_max_level(cells, view_cells, cell, requested_chunk_cells, max_level)
	finest_level := min(base_level, max_level)
	for l in finest_level ..= max_level {
		node_x0, node_z0, sub, _ := terrain_gpu_node_range(cells, l, subdivide, view_cells, eye_cell_x, eye_cell_z)
		pc := PC_Terrain_Build {
			heights_addr     = height_base,
			chunks_addr      = chunk_base,
			count_addr       = count_base,
			origin_x         = origin.x,
			origin_z         = origin.z,
			cell_size        = cell,
			eye_x            = eye_x,
			eye_z            = eye_z,
			view_distance    = view_distance,
			subdivide        = subdivide,
			ring_x           = windowed ? block_ring_x[l] : 0,
			ring_z           = windowed ? block_ring_z[l] : 0,
			base_level       = u32(finest_level),
			max_chunk_level  = u32(max_chunk_level),
			cells            = u32(cells),
			level            = u32(l),
			n_axis           = u32(sub),
			max_level        = u32(max_level),
			height_base      = offsets[l],
			height_width     = widths[l],
			step             = u32(1 << uint(l)),
			segments         = u32(TERRAIN_CHUNK_QUADS),
			index_count      = index_count,
			node_x0          = i32(node_x0),
			node_z0          = i32(node_z0),
			height_block_x0  = windowed ? block_x0[l] : 0,
			height_block_z0  = windowed ? block_z0[l] : 0,
			dither           = TERRAIN_LOD_DITHER,
			aabb_dense       = windowed ? 0 : 1,
		}
		// One workgroup per node; each workgroup parallelizes that node's sub-chunk scans.
		build_groups := u32(max(sub * sub, 1))
		if !vulkan_culling_dispatch_terrain_build(cmd, &pc, slot, build_groups) do return false
	}
	vulkan_culling_barrier_compute_to_compute(cmd)
	return true
}

// terrain_mesh_record_gpu_cull runs TerrainCull.comp once per active instance:
// frustum and view-distance cull, then emit a node, indirect command and AABB per
// surviving level. It resolves the camera from ctx.cullCameraEntity so the
// CullingBounds freeze pins terrain like the other geometry. `prepass_request`
// selects the prepass output set; it is ignored when there is no prepass draw
// (frozen cull) or the set is unavailable.
@(private)
terrain_mesh_record_gpu_cull :: proc(
	cmd: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	gpu: ^GPU_Scene,
	prepass_request: bool,
) -> bool {
	if cmd == {} || frame == nil || gpu == nil do return false
	if !terrain_mesh_active() do return false
	st := &DEBUG_STATE
	slot := int(BF_GPU_STATE.vulkan.frame_index)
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

	// GPU build uses the culling camera eye so the emitted LOD set matches the
	// frustum/Hi-Z cull. While the CullingBounds snapshot is frozen this is the
	// synthetic frozen camera, keeping the terrain chunk set pinned alongside the
	// frustum and debug readback instead of rebuilding around the detached view.
	eye_x, eye_z: f32
	eye_valid := false
	cam_idx := int(gpu.frame_active_camera)
	if renderer_get_culling_debug_frozen() {
		if dense := sparse_map_dense(&gpu.sparse.cameras, gpu.frame_cull_camera_entity); dense != INVALID_INDEX {
			cam_idx = int(dense)
		}
	}
	if cam_idx >= 0 && cam_idx < len(gpu.cameras.data) {
		eye_x = gpu.cameras.data[cam_idx].eye.x
		eye_z = gpu.cameras.data[cam_idx].eye.z
		eye_valid = true
	}

	// Which output set this cull fills. The prepass request is only raised when a
	// depth prepass will draw this frame (normal path or the freeze-transition
	// frame, where the active camera equals the frozen cull camera).
	prepass := prepass_request && terrain_prepass_cull_outputs_ready(slot)

	args := st.terrain_args_buffers[slot]
	nodes := st.terrain_node_buffers[slot]
	bounds := st.terrain_bounds_buffers[slot]
	candidates := st.terrain_candidate_count_buffers[slot]
	if prepass {
		args = st.terrain_prepass_args_buffers[slot]
		nodes = st.terrain_prepass_node_buffers[slot]
		bounds = st.terrain_prepass_bounds_buffers[slot]
		candidates = st.terrain_prepass_candidate_count_buffers[slot]
	}
	if st.terrain_chunk_buffers[slot].buffer == {} ||
	   args.buffer == {} || nodes.buffer == {} || bounds.buffer == {} || candidates.buffer == {} {
		return false
	}

	flags: u32
	if gpu.settings.frustum_culling do flags |= 4

	frame_ctx := frame.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr
	chunk_base := u64(st.terrain_chunk_buffers[slot].device_address)
	args_base := u64(args.device_address)
	node_base := u64(nodes.device_address)
	bounds_base := u64(bounds.device_address)
	candidate_base := u64(candidates.device_address)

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
		gpu_build := state.clip.gpu_build
		sync.mutex_unlock(&state.lock)

		if gpu_build && !st.terrain_slot_build_done[slot][i] {
			built := eye_valid && terrain_mesh_record_gpu_build(cmd, slot, i, eye_x, eye_z, cfg.view_distance, cfg.lod_subdivide, cfg.base_level, cfg.chunk_cells)
			st.terrain_slot_build_done[slot][i] = true
			if !built {
				// No camera or a missing buffer: draw nothing this frame rather than
				// letting the cull dereference a null build count.
				st.terrain_slot_upload_ok[slot][i] = false
				st.terrain_slot_cull_built[slot][i] = true
				continue
			}
		}

		count_offset := terrain_instance_offset(vk.DeviceSize(size_of(u32)), i)
		// CullingBounds readback: the cull records each candidate's coord/visible and
		// the Hi-Z pass clears `visible` for rejected chunks. One slot reuse stale.
		debug_addr: u64
		debug_enabled: u32
		if st.terrain_cull_debug_buffers[slot].buffer != {} {
			debug_addr = u64(st.terrain_cull_debug_buffers[slot].device_address) +
				u64(terrain_instance_offset(TERRAIN_CULL_DEBUG_BYTES, i))
			debug_enabled = 1
		}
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
			debug_addr                       = debug_addr,
			debug_enabled                    = debug_enabled,
		}
		if gpu_build {
			pc.chunk_count = u32(TERRAIN_CHUNK_CAP)
			pc.use_build_count = 1
			pc.build_count_addr = u64(st.terrain_build_count_buffers[slot].device_address) + u64(count_offset)
		}
		// One-shot cull input dump. `flags & 4` is the frustum-cull bit; when it is
		// clear (or the frustum resolves to a degenerate camera) every leaf survives,
		// which is exactly the all-blue / terrain-outside-frustum symptom.
		if terrain_probe_enabled() && !TERRAIN_CULL_PROBE_ONCE {
			TERRAIN_CULL_PROBE_ONCE = true
			cam_idx := int(gpu.frame_active_camera)
			eye := mth.Vec3{}
			if cam_idx >= 0 && cam_idx < len(gpu.cameras.data) {
				e := gpu.cameras.data[cam_idx].eye
				eye = {e.x, e.y, e.z}
			}
			fmt.printfln(
				"[BF_GPU/TERRAIN] cull frame=%d flags=%d frustum=%v gpu_build=%v debug=%v active_cam=%d/%d cull_entity=%d frozen=%v | origin=(%.2f,%.2f) cell=%.3f span=%.1f eye=(%.1f,%.1f,%.1f)",
				BF_GPU_STATE.module.frame_ctx.frame_idx, flags, gpu.settings.frustum_culling,
				gpu_build, debug_enabled != 0,
				cam_idx, gpu.frame_active_camera_entity, gpu.frame_cull_camera_entity,
				renderer_get_culling_debug_frozen(),
				origin.x, origin.z, cell, span, eye.x, eye.y, eye.z,
			)
		}
		if !vulkan_culling_dispatch_terrain_cull(cmd, &pc, slot, 1) do return false
		vulkan_culling_barrier_compute_to_compute(cmd)
		st.terrain_slot_cull_built[slot][i] = true
	}
	return true
}

// terrain_mesh_compact_against_hzb compacts instance `index`'s candidate args
// against the bound Hi-Z pyramid into `dest_args`, bumping `dest_count`. The
// prepass and shade passes use separate source and destination buffers so neither
// list clobbers the other.
@(private)
terrain_mesh_compact_against_hzb :: proc(
	cmd: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	index: int,
	source_args: Vulkan_Buffer,
	source_bounds: Vulkan_Buffer,
	source_candidates: Vulkan_Buffer,
	dest_args: Vulkan_Buffer,
	dest_count: Vulkan_Buffer,
	occlusion_mode: u32,
) -> bool {
	if cmd == {} || frame == nil do return false
	st := &DEBUG_STATE
	slot := int(BF_GPU_STATE.vulkan.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false

	count := st.terrain_slot_draw_count[slot][index]
	if source_args.buffer == {} ||
	   source_bounds.buffer == {} ||
	   source_candidates.buffer == {} ||
	   dest_args.buffer == {} ||
	   dest_count.buffer == {} {
		return false
	}
	if count == 0 do return true

	// The candidates were built earlier this frame; make them visible here.
	vulkan_culling_barrier_compute_to_compute(cmd)

	args_offset := terrain_instance_offset(TERRAIN_ARGS_BYTES, index)
	count_offset := terrain_instance_offset(vk.DeviceSize(size_of(u32)), index)

	// Reset the draw count as a transfer op so no thread races the reset.
	vulkan_cmd_fill_buffer(cmd, dest_count.buffer, count_offset, 4, 0)
	indirect_count_barrier(cmd, {.TRANSFER}, {.TRANSFER_WRITE}, {.COMPUTE_SHADER}, {.SHADER_READ, .SHADER_WRITE})

	pc := PC_Terrain_HZB {
		frame_global_context_buffer_addr = frame.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		source_args_addr                 = u64(source_args.device_address) + u64(args_offset),
		bounds_addr                      = u64(source_bounds.device_address) + u64(terrain_instance_offset(TERRAIN_BOUNDS_BYTES, index)),
		dest_args_addr                   = u64(dest_args.device_address) + u64(args_offset),
		draw_count_addr                  = u64(dest_count.device_address) + u64(count_offset),
		candidate_count_addr             = u64(source_candidates.device_address) + u64(count_offset),
		occlusion_mode                   = occlusion_mode,
	}
	if st.terrain_cull_debug_buffers[slot].buffer != {} {
		pc.debug_addr = u64(st.terrain_cull_debug_buffers[slot].device_address) +
			u64(terrain_instance_offset(TERRAIN_CULL_DEBUG_BYTES, index))
		pc.debug_enabled = 1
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
	// One-shot: the terrain-as-occludee gate. When `allowed` is false the terrain
	// draws the raw frustum candidates and can never reject anything behind a hill.
	if terrain_probe_enabled() && !TERRAIN_HZB_PROBE_ONCE {
		TERRAIN_HZB_PROBE_ONCE = true
		fmt.printfln(
			"[BF_GPU/TERRAIN] hzb allowed=%v frozen=%v prepass=%v active=%v",
			TERRAIN_HZB_ALLOWED, renderer_get_culling_debug_frozen(),
			vulkan_traditional_hzb_prepass_available(), terrain_mesh_active(),
		)
	}
	// While the CullingBounds snapshot is frozen the cull camera is pinned and the
	// Hi-Z pyramid was frozen on the transition frame for that same camera, so
	// compacting against it keeps the frozen occlusion result instead of drawing
	// the whole frozen frustum.
	if !TERRAIN_HZB_ALLOWED do return false
	if !terrain_mesh_active() do return false
	// Terrain self-occlusion is only sound against a pyramid matched to the cull
	// camera (build from this frame's depth, or the pyramid pinned on the freeze
	// frame). The temporal (previous-frame) pyramid under a live camera would pop
	// chunks in a frame late, so draw the frustum set when no fresh pyramid exists.
	if !vulkan_traditional_hzb_prepass_available() do return false
	st := &DEBUG_STATE
	slot := int(BF_GPU_STATE.vulkan.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false

	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		if !st.terrain_slot_upload_ok[slot][i] do continue
		if st.terrain_slot_hzb_compacted[slot][i] do continue
		// The depth prepass rebuilt this frame's pyramid, so use the tight test (0).
		mode := u32(0)
		if !terrain_mesh_compact_against_hzb(
			cmd, frame, i,
			st.terrain_args_buffers[slot],
			st.terrain_bounds_buffers[slot],
			st.terrain_candidate_count_buffers[slot],
			st.terrain_compact_args_buffers[slot],
			st.terrain_count_buffers[slot],
			mode,
		) {
			return false
		}
		st.terrain_slot_hzb_compacted[slot][i] = true
	}
	return true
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

// terrain_mesh_update_frame_roots publishes the per-frame lighting, sky probe
// and shadow addresses into every instance root once per frame slot. The static
// root prefix is only rewritten when the clipmap/decal/splat inputs change.
@(private)
terrain_mesh_update_frame_roots :: proc() {
	st := &DEBUG_STATE
	slot := int(BF_GPU_STATE.vulkan.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return
	if st.terrain_root_mapped[slot] == nil do return
	frame_id := BF_GPU_STATE.module.frame_ctx.frame_idx
	stamp := u64(frame_id) + 1
	if st.terrain_slot_frame_stamp[slot] == stamp do return
	st.terrain_slot_frame_stamp[slot] = stamp

	mod := &BF_GPU_STATE.module
	ambient := mod.settings.ambient_light
	if !(ambient >= 0.0 && ambient <= 8.0) do ambient = 1.0
	sun := mod.resolved_sun_dir
	if sun.x * sun.x + sun.y * sun.y + sun.z * sun.z <= 0.25 {
		sun = mod.environment.sun_direction
	}
	if sun.x * sun.x + sun.y * sun.y + sun.z * sun.z <= 0.25 do sun = TERRAIN_SUN
	sun_color := mod.resolved_sun_color
	sky_amb := mod.sky_ambient_color
	procedural: f32 = mod.procedural_sky ? 1.0 : 0.0
	wind := Core.atmosphere_wind_vector(mod.effective_atmosphere)
	wind_time := [4]f32{
		wind[0], wind[2], f32(frame_id) / 60.0,
		max(mod.effective_atmosphere.wind_speed, 0.0),
	}
	frame_addr := mod.frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr
	shadow_addr := vulkan_shadow_cascade_buffer_addr(slot)
	shadow_taps := mod.settings.shadow_pcf_taps
	shadow_enabled: u32 = 0
	if shadow_taps > 0 && shadow_addr != 0 && vulkan_shadow_bindless() != INVALID_INDEX {
		shadow_enabled = 1
	}
	frame_off := int(offset_of(Terrain_Root, lighting))
	frame_bytes := int(TERRAIN_ROOT_BYTES) - frame_off
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		if !st.terrain_slot_upload_ok[slot][i] do continue
		root_off := terrain_instance_offset(TERRAIN_ROOT_BYTES, i)
		root := cast(^Terrain_Root)rawptr(uintptr(st.terrain_root_mapped[slot]) + uintptr(root_off))
		root.lighting = {sun_color.x, sun_color.y, sun_color.z, procedural}
		root.sky_ambient = {sky_amb[0], sky_amb[1], sky_amb[2], procedural}
		root.wind_time = wind_time
		root.frame_global_context_buffer_addr = frame_addr
		root.shadow_cascade_buffer_addr = shadow_addr
		root.shadow_pcf_taps = shadow_taps
		root.shadow_enabled = shadow_enabled
		_ = vma.FlushAllocation(
			BF_GPU_STATE.vulkan.allocator,
			st.terrain_root_buffers[slot].allocation,
			vk.DeviceSize(root_off) + vk.DeviceSize(frame_off),
			vk.DeviceSize(frame_bytes),
		)
	}
}

@(private)
terrain_draw_source :: proc(
	slot, index: int,
	compacted: bool,
	compact_args: Vulkan_Buffer,
	compact_count: Vulkan_Buffer,
	raw_args: Vulkan_Buffer,
	raw_count: Vulkan_Buffer,
) -> (src: Terrain_Draw_Source, ok: bool) {
	st := &DEBUG_STATE
	count := st.terrain_slot_draw_count[slot][index]
	if count == 0 do return {}, false
	use_compact := compacted && compact_args.buffer != {} && compact_count.buffer != {}
	src.args_buffer = use_compact ? compact_args.buffer : raw_args.buffer
	src.count_buffer = use_compact ? compact_count.buffer : raw_count.buffer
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
terrain_mesh_record_indirect :: proc(cmd: vk.CommandBuffer, pipeline_override: rawptr = nil, use_prepared_depth: bool = false) -> bool {
	st := &DEBUG_STATE
	slot := int(BF_GPU_STATE.vulkan.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false
	if st.terrain_index_buffers[slot].buffer == {} || st.terrain_args_buffers[slot].buffer == {} do return false

	any_ready := false
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		if st.terrain_slot_upload_ok[slot][i] && st.terrain_slot_cull_built[slot][i] {
			any_ready = true
		}
	}
	if !any_ready do return false

	gpu := &BF_GPU_STATE.module.gpu
	camera_index := int(gpu.frame_active_camera)
	if camera_index < 0 || camera_index >= len(gpu.cameras.data) do return false
	camera := &gpu.cameras.data[camera_index]

	debug_code := terrain_debug_code()
	layout: vk.PipelineLayout
	if pipeline_override != nil {
		pipeline, override_layout := vulkan_pipeline_vk(pipeline_override)
		if pipeline == {} || override_layout == {} do return false
		vulkan_cmd_bind_graphics(cmd, pipeline)
		layout = override_layout
	} else {
		bound_layout, bound := terrain_mesh_bind_pipeline(cmd, slot, debug_code, use_prepared_depth)
		if !bound do return false
		layout = bound_layout
	}
	// Some terrain pipelines enable depth bias (thermal, generated surface);
	// DEPTH_BIAS is dynamic, so set it after the bind.
	vk.CmdSetDepthBias(cmd, 1.0, 0.0, 1.0)

	mat: Terrain_Material
	terrain_material_snapshot(&mat)
	terrain_mesh_update_frame_roots()
	params := Terrain_Draw_Params {
		eye_xy     = {camera.eye.x, camera.eye.y},
		eye_z      = camera.eye.z,
		debug_view = debug_code,
		view_proj  = camera.view_proj_vulkan,
		material0  = {mat.base_color.x, mat.base_color.y, mat.base_color.z, mat.grid_spacing},
		material1  = {mat.grid_strength, 0.0, 1.0, 0.0},
	}
	params_addr, params_ok := vulkan_param_scratch_copy(&params, size_of(Terrain_Draw_Params))
	if !params_ok do return false
	vk.CmdBindIndexBuffer(cmd, st.terrain_index_buffers[slot].buffer, 0, .UINT32)

	root_base := u64(st.terrain_root_buffers[slot].device_address)
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		if !st.terrain_slot_upload_ok[slot][i] || !st.terrain_slot_cull_built[slot][i] do continue
		src, ok := terrain_draw_source(
			slot, i,
			st.terrain_slot_hzb_compacted[slot][i],
			st.terrain_compact_args_buffers[slot],
			st.terrain_count_buffers[slot],
			st.terrain_args_buffers[slot],
			st.terrain_candidate_count_buffers[slot],
		)
		if !ok do continue
		pc := PC_Terrain {
			terrain_buffer_addr = root_base + u64(terrain_instance_offset(TERRAIN_ROOT_BYTES, i)),
			params_addr         = params_addr,
		}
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
// terrain depth into the Hi-Z prepass render scope. It draws the prepass cull's
// raw candidate list (frustum-only; terrain is never temporally occlusion-culled
// here - see vulkan_record_culling_passes) with the depth-only terrain pipeline,
// so the heightfield contributes complete occluders to this frame's pyramid.
@(private)
terrain_mesh_record_depth_prepass :: proc(cmd: vk.CommandBuffer) -> bool {
	st := &DEBUG_STATE
	if cmd == {} || st.terrain_depth_pipeline == nil do return false
	slot := int(BF_GPU_STATE.vulkan.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false
	if st.terrain_index_buffers[slot].buffer == {} do return false

	// The prepass draws the prepass cull's own args/node set when it exists, so an
	// earlier prepass draw can never alias the shade cull's later writes.
	use_prepass := terrain_prepass_cull_outputs_ready(slot)
	if use_prepass {
		if st.terrain_prepass_root_mapped[slot] == nil ||
		   st.terrain_prepass_args_buffers[slot].buffer == {} ||
		   st.terrain_prepass_candidate_count_buffers[slot].buffer == {} {
			return false
		}
	} else if st.terrain_args_buffers[slot].buffer == {} ||
	          st.terrain_candidate_count_buffers[slot].buffer == {} {
		return false
	}

	any_ready := false
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		if st.terrain_slot_upload_ok[slot][i] && st.terrain_slot_cull_built[slot][i] {
			any_ready = true
		}
	}
	if !any_ready do return false

	gpu := &BF_GPU_STATE.module.gpu
	camera_index := int(gpu.frame_active_camera)
	if camera_index < 0 || camera_index >= len(gpu.cameras.data) do return false
	camera := &gpu.cameras.data[camera_index]

	use_generated := st.terrain_generated && st.terrain_generated_depth_pipeline != nil
	active := st.terrain_depth_pipeline
	if use_generated do active = st.terrain_generated_depth_pipeline
	pipeline, layout := vulkan_pipeline_vk(active)
	if pipeline == {} || layout == {} do return false

	vulkan_cmd_bind_graphics(cmd, pipeline)
	vk.CmdSetDepthBias(cmd, 1.0, 0.0, 1.0)
	// The terrain pipeline layouts include the bindless set (set 1) so textured
	// decals and generated opacity masks can sample textures.
	vulkan_descriptor_bind_sets(cmd, .GRAPHICS, layout, 0, 3, slot)
	params := Terrain_Draw_Params {
		eye_xy    = {camera.eye.x, camera.eye.y},
		eye_z     = camera.eye.z,
		view_proj = camera.view_proj_vulkan,
	}
	params_addr, params_ok := vulkan_param_scratch_copy(&params, size_of(Terrain_Draw_Params))
	if !params_ok do return false
	vk.CmdBindIndexBuffer(cmd, st.terrain_index_buffers[slot].buffer, 0, .UINT32)

	root_header := st.terrain_root_buffers[slot]
	if use_prepass do root_header = st.terrain_prepass_root_buffers[slot]
	root_base := u64(root_header.device_address)
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		if !st.terrain_slot_upload_ok[slot][i] || !st.terrain_slot_cull_built[slot][i] do continue
		src, ok := terrain_draw_source(
			slot, i,
			false, {}, {},
			use_prepass ? st.terrain_prepass_args_buffers[slot] : st.terrain_args_buffers[slot],
			use_prepass ? st.terrain_prepass_candidate_count_buffers[slot] : st.terrain_candidate_count_buffers[slot],
		)
		if !ok do continue
		pc := PC_Terrain {
			terrain_buffer_addr = root_base + u64(terrain_instance_offset(TERRAIN_ROOT_BYTES, i)),
			params_addr         = params_addr,
		}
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

// terrain_mesh_record_shadow draws the terrain depth into one shadow cascade
// using the cascade light view-projection. It reuses the cull candidate list
// (already built this frame) and the depth-only terrain pipeline.
@(private)
terrain_mesh_record_shadow :: proc(cmd: vk.CommandBuffer, light_view_proj: mth.Mat4) -> bool {
	st := &DEBUG_STATE
	if cmd == {} do return false
	slot := int(BF_GPU_STATE.vulkan.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false
	if st.terrain_index_buffers[slot].buffer == {} do return false

	active: rawptr
	if st.terrain_generated && st.terrain_generated_shadow_pipeline != nil {
		active = st.terrain_generated_shadow_pipeline
	} else {
		active = st.terrain_shadow_pipeline
	}
	if active == nil do return false
	pipeline, layout := vulkan_pipeline_vk(active)
	if pipeline == {} || layout == {} do return false

	use_prepass := terrain_prepass_cull_outputs_ready(slot)
	if use_prepass {
		if st.terrain_prepass_root_mapped[slot] == nil ||
		   st.terrain_prepass_args_buffers[slot].buffer == {} ||
		   st.terrain_prepass_candidate_count_buffers[slot].buffer == {} {
			return false
		}
	} else if st.terrain_args_buffers[slot].buffer == {} ||
	          st.terrain_candidate_count_buffers[slot].buffer == {} {
		return false
	}

	any_ready := false
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		if st.terrain_slot_upload_ok[slot][i] && st.terrain_slot_cull_built[slot][i] do any_ready = true
	}
	if !any_ready do return false

	gpu := &BF_GPU_STATE.module.gpu
	camera_index := int(gpu.frame_active_camera)
	if camera_index < 0 || camera_index >= len(gpu.cameras.data) do return false
	camera := &gpu.cameras.data[camera_index]

	vulkan_cmd_bind_graphics(cmd, pipeline)
	vk.CmdSetDepthBias(cmd, 1.0, 0.0, 1.0)
	vulkan_descriptor_bind_sets(cmd, .GRAPHICS, layout, 0, 3, slot)
	params := Terrain_Draw_Params {
		eye_xy    = {camera.eye.x, camera.eye.y},
		eye_z     = camera.eye.z,
		view_proj = light_view_proj,
	}
	params_addr, params_ok := vulkan_param_scratch_copy(&params, size_of(Terrain_Draw_Params))
	if !params_ok do return false
	vk.CmdBindIndexBuffer(cmd, st.terrain_index_buffers[slot].buffer, 0, .UINT32)

	root_header := st.terrain_root_buffers[slot]
	if use_prepass do root_header = st.terrain_prepass_root_buffers[slot]
	root_base := u64(root_header.device_address)
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		if !st.terrain_slot_upload_ok[slot][i] || !st.terrain_slot_cull_built[slot][i] do continue
		src, ok := terrain_draw_source(
			slot, i,
			false, {}, {},
			use_prepass ? st.terrain_prepass_args_buffers[slot] : st.terrain_args_buffers[slot],
			use_prepass ? st.terrain_prepass_candidate_count_buffers[slot] : st.terrain_candidate_count_buffers[slot],
		)
		if !ok do continue
		pc := PC_Terrain {
			terrain_buffer_addr = root_base + u64(terrain_instance_offset(TERRAIN_ROOT_BYTES, i)),
			params_addr         = params_addr,
		}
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
terrain_mesh_record_overdraw :: proc(cmd: vk.CommandBuffer, depth_test: bool = false) -> bool {
	st := &DEBUG_STATE
	slot := int(BF_GPU_STATE.vulkan.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false
	active := st.terrain_overdraw_pipeline
	if depth_test do active = st.terrain_overdraw_depth_pipeline
	if active == nil do return false
	if st.terrain_index_buffers[slot].buffer == {} || st.terrain_args_buffers[slot].buffer == {} do return false

	any_ready := false
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		if st.terrain_slot_upload_ok[slot][i] && st.terrain_slot_cull_built[slot][i] {
			any_ready = true
		}
	}
	if !any_ready do return false

	pipeline, layout := vulkan_pipeline_vk(active)
	if pipeline == {} || layout == {} do return false

	gpu := &BF_GPU_STATE.module.gpu
	camera_index := int(gpu.frame_active_camera)
	if camera_index < 0 || camera_index >= len(gpu.cameras.data) do return false
	camera := &gpu.cameras.data[camera_index]

	vulkan_cmd_bind_graphics(cmd, pipeline)
	vk.CmdSetDepthBias(cmd, 1.0, 0.0, 1.0)
	params := Terrain_Draw_Params {
		eye_xy    = {camera.eye.x, camera.eye.y},
		eye_z     = camera.eye.z,
		view_proj = camera.view_proj_vulkan,
	}
	params_addr, params_ok := vulkan_param_scratch_copy(&params, size_of(Terrain_Draw_Params))
	if !params_ok do return false
	vk.CmdBindIndexBuffer(cmd, st.terrain_index_buffers[slot].buffer, 0, .UINT32)

	root_base := u64(st.terrain_root_buffers[slot].device_address)
	for i in 0 ..< TERRAIN_MAX_INSTANCES {
		if !st.terrain_slot_upload_ok[slot][i] || !st.terrain_slot_cull_built[slot][i] do continue
		src, ok := terrain_draw_source(
			slot, i,
			st.terrain_slot_hzb_compacted[slot][i],
			st.terrain_compact_args_buffers[slot],
			st.terrain_count_buffers[slot],
			st.terrain_args_buffers[slot],
			st.terrain_candidate_count_buffers[slot],
		)
		if !ok do continue
		pc := PC_Terrain {
			terrain_buffer_addr = root_base + u64(terrain_instance_offset(TERRAIN_ROOT_BYTES, i)),
			params_addr         = params_addr,
		}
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

// terrain_mesh_record_shadow