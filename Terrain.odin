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
import "core:os"
import "core:sync"
import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"
import Core "../../Core"
import mth "../../Core/BF_Math"

TERRAIN_INDEX_CAP :: 786_432
TERRAIN_CHUNK_CAP :: 4_096
// Tile grid axis cap: the editor caps terrain at 1024 cells / 16-cell tiles.
TERRAIN_TILE_AXIS_MAX :: 64
// Height field cap: 1024 cells + 1 sample per axis.
TERRAIN_HEIGHT_WIDTH_MAX :: 1025
TERRAIN_HEIGHT_CAP :: TERRAIN_HEIGHT_WIDTH_MAX * TERRAIN_HEIGHT_WIDTH_MAX

TERRAIN_INDEX_BYTES  :: vk.DeviceSize(size_of(u32) * TERRAIN_INDEX_CAP)
TERRAIN_ARGS_BYTES   :: vk.DeviceSize(size_of(GPU_Indirect_Command) * TERRAIN_CHUNK_CAP)
TERRAIN_HEIGHT_BYTES :: vk.DeviceSize(size_of(f32) * TERRAIN_HEIGHT_CAP)
TERRAIN_NODE_BYTES   :: vk.DeviceSize(size_of(Terrain_Node) * TERRAIN_CHUNK_CAP)
TERRAIN_ROOT_BYTES   :: vk.DeviceSize(size_of(Terrain_Root))

// Terrain-as-occludee. Bounds is two vec4s (min.xyz, max.xyz) so the std430
// stride matches TerrainBoundsBuffer in TerrainHzbCulling.comp.
Terrain_HZB_Bounds :: struct {
	min: [4]f32,
	max: [4]f32,
}

TERRAIN_BOUNDS_BYTES :: vk.DeviceSize(size_of(Terrain_HZB_Bounds) * TERRAIN_CHUNK_CAP)

// Terrain_Chunk_Desc mirrors Core.Terrain_Mesh_Chunk (64 bytes) as the GPU cull
// reads it: scalar-aligned per-LOD index arrays into the shared index buffer.
TERRAIN_CHUNK_DESC_BYTES :: vk.DeviceSize(size_of(Core.Terrain_Mesh_Chunk) * TERRAIN_CHUNK_CAP)
#assert(size_of(Core.Terrain_Mesh_Chunk) == 64)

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
	chunk_count:                      u32,
	lod_count:                        u32,
	use_runtime:                      u32,
	auto_lod:                         u32,
	use_frustum:                      u32,
	reset_state:                      u32,
	// Non-zero on the frame's final culling pass: only then is the hysteresis
	// state written back, so a prepass + shade re-run does not step LOD twice.
	commit_state:                     u32,
	origin_x:                         f32,
	origin_z:                         f32,
	cell_size:                        f32,
	chunk_edge:                       f32,
	tile_cells:                       f32,
	authored_lod:                     f32,
	lod0_distance:                    f32,
	band_unit:                        f32,
	view_distance:                    f32,
}

#assert(size_of(PC_Terrain_Cull) <= 128)

// Terrain_Node is one visible chunk's GPU constants. The vertex shader reads it
// by gl_InstanceIndex (the indirect command's firstInstance), derives the grid
// coordinate from gl_VertexIndex, samples the height field and morphs toward the
// next coarser grid. Laid out as three std430 vec4s.
Terrain_Node :: struct {
	gp:    [4]f32, // grid x0, grid z0, cells x, cells z
	grid:  [4]f32, // step (cells), cols, rows, lod
	morph: [4]f32, // morph band low/high (metres), reserved, reserved
}

#assert(size_of(Terrain_Node) == 48)

// Terrain_Root is the header reached through the push constant's buffer
// reference: the height field buffer, the node array buffer and the mesh
// transform constants (u64,u64,vec4).
Terrain_Root :: struct {
	heights: u64, // TerrainHeightBuffer device address
	nodes:   u64, // TerrainNodeBuffer device address
	mesh:    [4]f32, // origin.x, origin.z, cell_size, height_width
}

#assert(size_of(Terrain_Root) == 32)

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
	lock:         sync.Mutex,
	revision:     u64,
	index_count:  int,
	chunk_count:  int,
	height_width: u32,
	cell_size:    f32,
	origin:       [3]f32,
	chunk_edge:   f32,
	lod_distance: f32,
	auto_lod:     bool,
	heights:      [TERRAIN_HEIGHT_CAP]f32,
	indices:      [TERRAIN_INDEX_CAP]u32,
	chunks:       [TERRAIN_CHUNK_CAP]Core.Terrain_Mesh_Chunk,
}

@(private)
TERRAIN_MESH: Terrain_Mesh_State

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

// terrain_mesh_set copies the authored height field and LOD index templates
// into the renderer's staging state. The GPU upload happens on the recording
// thread, once per revision.
terrain_mesh_set :: proc(desc: ^Core.Terrain_Mesh_Desc) -> bool {
	if desc == nil do return false
	if desc.height_width > TERRAIN_HEIGHT_WIDTH_MAX ||
	   desc.index_count > TERRAIN_INDEX_CAP ||
	   desc.chunk_count > TERRAIN_CHUNK_CAP {
		log.warnf(
			"[BF_GPU] terrain mesh rejected: height %d, %d indices, %d chunks (cap %d/%d/%d)",
			desc.height_width, desc.index_count, desc.chunk_count,
			TERRAIN_HEIGHT_WIDTH_MAX, TERRAIN_INDEX_CAP, TERRAIN_CHUNK_CAP,
		)
		return false
	}
	height_samples := int(desc.height_width) * int(desc.height_width)
	if height_samples > 0 && desc.heights == nil do return false
	if desc.index_count > 0 && desc.indices == nil do return false
	if desc.chunk_count > 0 && desc.chunks == nil do return false

	sync.mutex_lock(&TERRAIN_MESH.lock)
	TERRAIN_MESH.height_width = desc.height_width
	TERRAIN_MESH.cell_size = desc.cell_size
	for i in 0 ..< height_samples do TERRAIN_MESH.heights[i] = desc.heights[i]
	TERRAIN_MESH.index_count = int(desc.index_count)
	for i in 0 ..< TERRAIN_MESH.index_count do TERRAIN_MESH.indices[i] = desc.indices[i]
	TERRAIN_MESH.chunk_count = int(desc.chunk_count)
	for i in 0 ..< TERRAIN_MESH.chunk_count do TERRAIN_MESH.chunks[i] = desc.chunks[i]
	TERRAIN_MESH.origin = desc.origin
	TERRAIN_MESH.chunk_edge = desc.chunk_edge
	TERRAIN_MESH.lod_distance = desc.lod_distance
	TERRAIN_MESH.auto_lod = desc.auto_lod
	TERRAIN_MESH.revision += 1
	sync.mutex_unlock(&TERRAIN_MESH.lock)
	return true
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
	TERRAIN_MESH.index_count = 0
	TERRAIN_MESH.chunk_count = 0
	TERRAIN_MESH.height_width = 0
	TERRAIN_MESH.revision += 1
	sync.mutex_unlock(&TERRAIN_MESH.lock)
}

@(private)
terrain_mesh_active :: proc() -> bool {
	sync.mutex_lock(&TERRAIN_MESH.lock)
	active := TERRAIN_MESH.chunk_count > 0 && TERRAIN_MESH.index_count > 0
	sync.mutex_unlock(&TERRAIN_MESH.lock)
	return active
}

@(private = "file")
terrain_hash_mix :: #force_inline proc(h: ^u64, v: u64) {
	h^ ~= v
	h^ *= 1099511628211
}

// terrain_mesh_layout_signature_locked hashes everything that decides the
// shared index buffer contents (topology), but not the heights. An unchanged
// signature means the index buffer need not be re-uploaded; a sculpt edit is a
// height-only upload.
@(private = "file")
terrain_mesh_layout_signature_locked :: proc() -> u64 {
	h := u64(14695981039346656037)
	terrain_hash_mix(&h, u64(TERRAIN_MESH.chunk_count))
	terrain_hash_mix(&h, u64(TERRAIN_MESH.index_count))
	for i in 0 ..< TERRAIN_MESH.chunk_count {
		chunk := &TERRAIN_MESH.chunks[i]
		terrain_hash_mix(&h, u64(transmute(u32)chunk.coord[0]))
		terrain_hash_mix(&h, u64(transmute(u32)chunk.coord[1]))
		terrain_hash_mix(&h, u64(chunk.size[0]))
		terrain_hash_mix(&h, u64(chunk.size[1]))
		for lod in 0 ..< Core.TERRAIN_MESH_LOD_COUNT {
			terrain_hash_mix(&h, u64(chunk.first_index[lod]))
			terrain_hash_mix(&h, u64(chunk.index_count[lod]))
		}
	}
	return h
}

// terrain_mesh_upload_slot copies the height field and, when the topology
// changed, the shared LOD index buffer into this frame slot, then writes the root
// header that points the vertex shader at both. A sculpt edit changes only
// heights, so the index buffer stays put.
@(private)
terrain_mesh_upload_slot :: proc(slot: int) -> bool {
	st := &DEBUG_STATE
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false
	if st.terrain_index_mapped[slot] == nil ||
	   st.terrain_height_mapped[slot] == nil ||
	   st.terrain_root_mapped[slot] == nil ||
	   st.terrain_chunk_mapped[slot] == nil {
		return false
	}

	sync.mutex_lock(&TERRAIN_MESH.lock)
	revision := TERRAIN_MESH.revision
	if st.terrain_uploaded_revision[slot] == revision {
		sync.mutex_unlock(&TERRAIN_MESH.lock)
		return true
	}
	nindices := min(TERRAIN_MESH.index_count, TERRAIN_INDEX_CAP)
	width := int(TERRAIN_MESH.height_width)
	if width < 0 do width = 0
	samples := min(width * width, TERRAIN_HEIGHT_CAP)
	layout := terrain_mesh_layout_signature_locked()

	dst_indices := cast([^]u32)st.terrain_index_mapped[slot]
	dst_heights := cast([^]f32)st.terrain_height_mapped[slot]
	dst_chunks := cast([^]Core.Terrain_Mesh_Chunk)st.terrain_chunk_mapped[slot]
	nchunks := min(TERRAIN_MESH.chunk_count, TERRAIN_CHUNK_CAP)

	first_time := st.terrain_uploaded_revision[slot] == 0
	index_changed := first_time || st.terrain_uploaded_layout[slot] != layout
	if index_changed {
		for i in 0 ..< nindices do dst_indices[i] = TERRAIN_MESH.indices[i]
		st.terrain_uploaded_layout[slot] = layout
	}
	for i in 0 ..< samples do dst_heights[i] = TERRAIN_MESH.heights[i]
	// The GPU cull reads the chunk AABBs and per-LOD index ranges; both change on
	// a sculpt edit, so refresh them with the heights.
	for i in 0 ..< nchunks do dst_chunks[i] = TERRAIN_MESH.chunks[i]

	root := cast(^Terrain_Root)st.terrain_root_mapped[slot]
	root.heights = u64(st.terrain_height_buffers[slot].device_address)
	root.nodes = u64(st.terrain_node_buffers[slot].device_address)
	root.mesh = {
		TERRAIN_MESH.origin.x, TERRAIN_MESH.origin.z,
		TERRAIN_MESH.cell_size, f32(width),
	}
	sync.mutex_unlock(&TERRAIN_MESH.lock)

	if index_changed && nindices > 0 {
		_ = vma.FlushAllocation(
			VULKAN_STATE.allocator,
			st.terrain_index_buffers[slot].allocation,
			0,
			vk.DeviceSize(u64(nindices) * u64(size_of(u32))),
		)
	}
	if samples > 0 {
		_ = vma.FlushAllocation(
			VULKAN_STATE.allocator,
			st.terrain_height_buffers[slot].allocation,
			0,
			vk.DeviceSize(u64(samples) * u64(size_of(f32))),
		)
	}
	_ = vma.FlushAllocation(
		VULKAN_STATE.allocator,
		st.terrain_root_buffers[slot].allocation,
		0,
		TERRAIN_ROOT_BYTES,
	)
	if nchunks > 0 {
		_ = vma.FlushAllocation(
			VULKAN_STATE.allocator,
			st.terrain_chunk_buffers[slot].allocation,
			0,
			vk.DeviceSize(u64(nchunks) * u64(size_of(Core.Terrain_Mesh_Chunk))),
		)
	}
	st.terrain_uploaded_revision[slot] = revision
	return true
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

// terrain_runtime_config snapshots the current runtime terrain policy.
terrain_runtime_config :: proc(settings: ^GPU_Runtime_Settings) -> Terrain_Runtime_Config {
	if settings == nil do return {}
	return Terrain_Runtime_Config {
		hidden        = settings.terrain_quality == u8(Core.Terrain_Quality.Off),
		use_runtime   = settings.terrain_lod0_chunks > 0 &&
			settings.terrain_quality != u8(Core.Terrain_Quality.Off),
		view_distance = settings.terrain_view_distance,
		lod0_chunks   = settings.terrain_lod0_chunks,
		lod_count     = settings.terrain_lod_count,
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
	st.terrain_slot_upload_ok[slot] = false
	st.terrain_slot_cull_built[slot] = false
	if !terrain_mesh_active() do return
	if st.terrain_args_mapped[slot] == nil do return

	gpu := &MODULE_STATE_VALUE.gpu
	if terrain_runtime_config(&gpu.settings).hidden do return
	if !VULKAN_STATE.draw_indirect_first_instance_available {
		if !TERRAIN_FIRST_INSTANCE_WARNED {
			TERRAIN_FIRST_INSTANCE_WARNED = true
			log.warn("[BF_GPU] terrain: drawIndirectFirstInstance unsupported; terrain hidden")
		}
		return
	}

	// Upload the slot's pages here so the GPU cull below and the draw read the
	// same revision.
	if !terrain_mesh_upload_slot(slot) do return
	st.terrain_slot_upload_ok[slot] = true

	sync.mutex_lock(&TERRAIN_MESH.lock)
	nchunks := u32(min(TERRAIN_MESH.chunk_count, TERRAIN_CHUNK_CAP))
	layout := terrain_mesh_layout_signature_locked()
	sync.mutex_unlock(&TERRAIN_MESH.lock)
	st.terrain_slot_draw_count[slot] = nchunks
	// Reset this slot's hysteresis state when the chunk layout changed.
	if layout != st.terrain_lod_layout[slot] {
		st.terrain_lod_layout[slot] = layout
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
	count := st.terrain_slot_draw_count[slot]
	if count == 0 {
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
	lod_count := clamp(cfg.lod_count, 1, u32(Core.TERRAIN_MESH_LOD_COUNT))
	tile_cells := int(edge / cell + 0.5)
	if tile_cells < 1 do tile_cells = 1
	band_unit := f32(0)
	if cfg.use_runtime && lod0_distance > 0 {
		band_unit = lod0_distance
	} else if authored_lod > 0 {
		band_unit = authored_lod
	}

	pc := PC_Terrain_Cull {
		frame_global_context_buffer_addr = frame.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		chunks_addr                      = u64(st.terrain_chunk_buffers[slot].device_address),
		args_addr                        = u64(st.terrain_args_buffers[slot].device_address),
		nodes_addr                       = u64(st.terrain_node_buffers[slot].device_address),
		bounds_addr                      = u64(st.terrain_bounds_buffers[slot].device_address),
		candidate_count_addr             = u64(st.terrain_candidate_count_buffers[slot].device_address),
		lod_state_addr                   = u64(st.terrain_lod_buffers[slot].device_address),
		chunk_count                      = count,
		lod_count                        = lod_count,
		use_runtime                      = cfg.use_runtime ? 1 : 0,
		auto_lod                         = auto_lod ? 1 : 0,
		use_frustum                      = gpu.settings.frustum_culling ? 1 : 0,
		reset_state                      = st.terrain_slot_reset_lod[slot] ? 1 : 0,
		commit_state                     = commit_state ? 1 : 0,
		origin_x                         = origin.x,
		origin_z                         = origin.z,
		cell_size                        = cell,
		chunk_edge                       = edge,
		tile_cells                       = f32(tile_cells),
		authored_lod                     = authored_lod,
		lod0_distance                    = lod0_distance,
		band_unit                        = band_unit,
		view_distance                    = cfg.view_distance,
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

// terrain_mesh_record_hzb_cull compacts this frame's GPU-built terrain candidates
// against the previous-frame Hi-Z pyramid. Runs inside the culling compute chain
// before the traditional pass; on success the draw uses
// vkCmdDrawIndexedIndirectCount.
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

	count := st.terrain_slot_draw_count[slot]
	if st.terrain_args_buffers[slot].buffer == {} ||
	   st.terrain_bounds_buffers[slot].buffer == {} ||
	   st.terrain_compact_args_buffers[slot].buffer == {} ||
	   st.terrain_count_buffers[slot].buffer == {} ||
	   st.terrain_candidate_count_buffers[slot].buffer == {} {
		return false
	}
	if count == 0 {
		st.terrain_slot_hzb_compacted[slot] = true
		return true
	}

	// The candidates were built earlier this frame; make them visible here.
	vulkan_culling_barrier_compute_to_compute(cmd)

	// Reset the draw count as a transfer op so no thread races the reset.
	vk.CmdFillBuffer(cmd, st.terrain_count_buffers[slot].buffer, 0, 4, 0)
	indirect_count_barrier(cmd, {.TRANSFER}, {.TRANSFER_WRITE}, {.COMPUTE_SHADER}, {.SHADER_READ, .SHADER_WRITE})

	pc := PC_Terrain_HZB {
		frame_global_context_buffer_addr = frame.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		source_args_addr                 = u64(st.terrain_args_buffers[slot].device_address),
		bounds_addr                      = u64(st.terrain_bounds_buffers[slot].device_address),
		dest_args_addr                   = u64(st.terrain_compact_args_buffers[slot].device_address),
		draw_count_addr                  = u64(st.terrain_count_buffers[slot].device_address),
		candidate_count_addr             = u64(st.terrain_candidate_count_buffers[slot].device_address),
	}
	workgroup := vulkan_compute_workgroup(CULLING_WORKGROUP_SIZE)
	groups := (count + workgroup - 1) / workgroup
	if !vulkan_culling_dispatch_terrain_hzb(cmd, &pc, slot, groups) {
		return false
	}

	// Publish the compacted args and count to the indirect draw.
	indirect_count_barrier(cmd, {.COMPUTE_SHADER}, {.SHADER_WRITE}, {.DRAW_INDIRECT}, {.INDIRECT_COMMAND_READ})
	st.terrain_slot_hzb_compacted[slot] = true
	return true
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
// into the Hi-Z prepass render scope. It uses the candidate args (the Hi-Z
// compaction has not run yet) and the depth-only terrain pipeline, so the
// heightfield contributes occluders to this frame's pyramid without shading.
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
		st.terrain_args_buffers[slot].buffer,
		0,
		st.terrain_candidate_count_buffers[slot].buffer,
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
