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

TERRAIN_VERTEX_CAP :: 131_072
TERRAIN_INDEX_CAP  :: 786_432
TERRAIN_CHUNK_CAP  :: 4_096

TERRAIN_INDEX_BYTES :: vk.DeviceSize(size_of(u32) * TERRAIN_INDEX_CAP)
TERRAIN_ARGS_BYTES  :: vk.DeviceSize(size_of(GPU_Indirect_Command) * TERRAIN_CHUNK_CAP)

// Terrain-as-occludee. Bounds is two vec4s (min.xyz, max.xyz) so the std430
// stride matches TerrainBoundsBuffer in TerrainHzbCulling.comp.
Terrain_HZB_Bounds :: struct {
	min: [4]f32,
	max: [4]f32,
}

TERRAIN_BOUNDS_BYTES :: vk.DeviceSize(size_of(Terrain_HZB_Bounds) * TERRAIN_CHUNK_CAP)

// TerrainHzbCulling.comp push constant. `candidate_count` bounds the dispatch.
PC_Terrain_HZB :: struct {
	frame_global_context_buffer_addr: u64,
	source_args_addr:                 u64,
	bounds_addr:                      u64,
	dest_args_addr:                   u64,
	draw_count_addr:                  u64,
	candidate_count:                  u32,
	_pad:                             u32,
}

#assert(size_of(PC_Terrain_HZB) == 48)

@(private)
Terrain_Mesh_State :: struct {
	lock:         sync.Mutex,
	revision:     u64,
	vertex_count: int,
	index_count:  int,
	chunk_count:  int,
	origin:       [3]f32,
	chunk_edge:   f32,
	lod_distance: f32,
	auto_lod:     bool,
	verts:        [TERRAIN_VERTEX_CAP]Debug_Line_Vertex,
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

// CullingBounds freeze: the terrain cull frustum + eye captured on the first
// frozen frame. While frozen the terrain is culled against this fixed frustum
// (and the live Hi-Z is bypassed) so the captured visible set stays put as the
// camera flies around it, instead of re-culling every frame off the live camera.
@(private)
TERRAIN_CULL_FROZEN: bool
@(private)
TERRAIN_CULL_FROZEN_EYE: mth.Vec3
@(private)
TERRAIN_CULL_FROZEN_FRUSTUM: Cpu_Frustum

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

// terrain_mesh_set copies the authored mega mesh into the renderer's staging
// state. The upload happens on the recording thread, once per revision.
terrain_mesh_set :: proc(desc: ^Core.Terrain_Mesh_Desc) -> bool {
	if desc == nil do return false
	if desc.vertex_count > TERRAIN_VERTEX_CAP ||
	   desc.index_count > TERRAIN_INDEX_CAP ||
	   desc.chunk_count > TERRAIN_CHUNK_CAP {
		log.warnf(
			"[BF_GPU] terrain mesh rejected: %d verts, %d indices, %d chunks (cap %d/%d/%d)",
			desc.vertex_count, desc.index_count, desc.chunk_count,
			TERRAIN_VERTEX_CAP, TERRAIN_INDEX_CAP, TERRAIN_CHUNK_CAP,
		)
		return false
	}
	if desc.vertex_count > 0 && desc.vertices == nil do return false
	if desc.index_count > 0 && desc.indices == nil do return false
	if desc.chunk_count > 0 && desc.chunks == nil do return false

	sync.mutex_lock(&TERRAIN_MESH.lock)
	TERRAIN_MESH.vertex_count = int(desc.vertex_count)
	for i in 0 ..< TERRAIN_MESH.vertex_count {
		v := desc.vertices[i]
		TERRAIN_MESH.verts[i] = Debug_Line_Vertex {
			position = {v.position[0], v.position[1], v.position[2], 1.0},
			color    = v.color,
		}
	}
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
	TERRAIN_MESH.vertex_count = 0
	TERRAIN_MESH.index_count = 0
	TERRAIN_MESH.chunk_count = 0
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

// terrain_mesh_layout_signature_locked hashes everything that decides where a
// chunk's page lives, but not its heights. An unchanged signature means page
// offsets are stable, so an upload can copy only the changed pages.
@(private = "file")
terrain_mesh_layout_signature_locked :: proc() -> u64 {
	h := u64(14695981039346656037)
	terrain_hash_mix(&h, u64(TERRAIN_MESH.chunk_count))
	terrain_hash_mix(&h, u64(TERRAIN_MESH.vertex_count))
	terrain_hash_mix(&h, u64(TERRAIN_MESH.index_count))
	for i in 0 ..< TERRAIN_MESH.chunk_count {
		chunk := &TERRAIN_MESH.chunks[i]
		terrain_hash_mix(&h, u64(transmute(u32)chunk.coord[0]))
		terrain_hash_mix(&h, u64(transmute(u32)chunk.coord[1]))
		terrain_hash_mix(&h, u64(chunk.vertex_base))
		terrain_hash_mix(&h, u64(chunk.vertex_count))
		terrain_hash_mix(&h, u64(chunk.index_base))
		terrain_hash_mix(&h, u64(chunk.index_span))
		for lod in 0 ..< Core.TERRAIN_MESH_LOD_COUNT {
			terrain_hash_mix(&h, u64(chunk.first_index[lod]))
			terrain_hash_mix(&h, u64(chunk.index_count[lod]))
		}
	}
	return h
}

// terrain_mesh_upload_slot copies the current revision into this frame slot's
// vertex/index buffers. When the mesh layout (chunk count and page ranges) is
// unchanged it copies and flushes only the chunk pages whose bytes changed, so a
// sculpt edit never re-uploads the whole mega mesh.
@(private)
terrain_mesh_upload_slot :: proc(slot: int) -> bool {
	st := &DEBUG_STATE
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false
	if st.mesh_mapped[slot] == nil || st.terrain_index_mapped[slot] == nil do return false

	sync.mutex_lock(&TERRAIN_MESH.lock)
	revision := TERRAIN_MESH.revision
	if st.terrain_uploaded_revision[slot] == revision {
		sync.mutex_unlock(&TERRAIN_MESH.lock)
		return true
	}
	nverts := TERRAIN_MESH.vertex_count
	nindices := TERRAIN_MESH.index_count

	dst_verts := cast([^]Debug_Line_Vertex)st.mesh_mapped[slot]
	dst_indices := cast([^]u32)st.terrain_index_mapped[slot]
	layout := terrain_mesh_layout_signature_locked()

	v_lo, v_hi, i_lo, i_hi: int
	have_v, have_i: bool

	full := st.terrain_uploaded_revision[slot] == 0 || st.terrain_uploaded_layout[slot] != layout
	if full {
		for i in 0 ..< nverts do dst_verts[i] = TERRAIN_MESH.verts[i]
		for i in 0 ..< nindices do dst_indices[i] = TERRAIN_MESH.indices[i]
		v_lo, v_hi, have_v = 0, nverts, nverts > 0
		i_lo, i_hi, have_i = 0, nindices, nindices > 0
		st.terrain_uploaded_layout[slot] = layout
	} else {
		for ci in 0 ..< TERRAIN_MESH.chunk_count {
			chunk := &TERRAIN_MESH.chunks[ci]

			v0 := min(int(chunk.vertex_base), nverts)
			v1 := min(v0 + int(chunk.vertex_count), nverts)
			changed := false
			for i in v0 ..< v1 {
				if dst_verts[i].position != TERRAIN_MESH.verts[i].position ||
				   dst_verts[i].color != TERRAIN_MESH.verts[i].color {
					dst_verts[i] = TERRAIN_MESH.verts[i]
					changed = true
				}
			}
			if changed {
				if !have_v { v_lo, v_hi = v0, v1 } else { v_lo = min(v_lo, v0); v_hi = max(v_hi, v1) }
				have_v = true
			}

			i0 := min(int(chunk.index_base), nindices)
			i1 := min(i0 + int(chunk.index_span), nindices)
			changed = false
			for i in i0 ..< i1 {
				if dst_indices[i] != TERRAIN_MESH.indices[i] {
					dst_indices[i] = TERRAIN_MESH.indices[i]
					changed = true
				}
			}
			if changed {
				if !have_i { i_lo, i_hi = i0, i1 } else { i_lo = min(i_lo, i0); i_hi = max(i_hi, i1) }
				have_i = true
			}
		}
	}
	sync.mutex_unlock(&TERRAIN_MESH.lock)

	if have_v {
		_ = vma.FlushAllocation(
			VULKAN_STATE.allocator,
			st.mesh_buffers[slot].allocation,
			vk.DeviceSize(v_lo) * vk.DeviceSize(size_of(Debug_Line_Vertex)),
			vk.DeviceSize(v_hi - v_lo) * vk.DeviceSize(size_of(Debug_Line_Vertex)),
		)
	}
	if have_i {
		_ = vma.FlushAllocation(
			VULKAN_STATE.allocator,
			st.terrain_index_buffers[slot].allocation,
			vk.DeviceSize(i_lo) * vk.DeviceSize(size_of(u32)),
			vk.DeviceSize(i_hi - i_lo) * vk.DeviceSize(size_of(u32)),
		)
	}
	st.terrain_uploaded_revision[slot] = revision
	return true
}

// terrain_mesh_lod_for picks a pre-baked LOD from distance to the chunk centre.
@(private)
terrain_mesh_lod_for :: proc(chunk: ^Core.Terrain_Mesh_Chunk, centre: mth.Vec3, eye: mth.Vec3, lod_distance: f32, auto_lod: bool) -> int {
	if !auto_lod || !(lod_distance > 0) do return 0
	dx := centre.x - eye.x
	dy := centre.y - eye.y
	dz := centre.z - eye.z
	dist := math.sqrt(dx * dx + dy * dy + dz * dz)
	lod := 0
	threshold := lod_distance
	for lod + 1 < Core.TERRAIN_MESH_LOD_COUNT && dist > threshold {
		threshold *= 2
		lod += 1
	}
	// Walk down to the nearest baked level if the upper levels were not built.
	for lod > 0 && chunk.index_count[lod] == 0 do lod -= 1
	return lod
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

// Per-chunk LOD chosen last frame, for hysteresis. Reset when the uploaded page
// layout changes (chunk indices are stable otherwise).
@(private)
TERRAIN_LOD_STATE: [TERRAIN_CHUNK_CAP]u8
@(private)
TERRAIN_LOD_STATE_LAYOUT: u64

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

// terrain_mesh_build_commands culls chunks and writes the indirect args. The
// renderer issues one vkCmdDrawIndexedIndirect over the returned count.
@(private)
terrain_mesh_build_commands :: proc(
	slot: int,
	eye: mth.Vec3,
	frustum: Cpu_Frustum,
	use_frustum: bool,
	cfg: Terrain_Runtime_Config,
	layout: u64,
) -> u32 {
	st := &DEBUG_STATE
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT || st.terrain_args_mapped[slot] == nil {
		return 0
	}
	if cfg.hidden do return 0
	args := cast([^]GPU_Indirect_Command)st.terrain_args_mapped[slot]
	bounds := cast([^]Terrain_HZB_Bounds)st.terrain_bounds_mapped[slot]

	sync.mutex_lock(&TERRAIN_MESH.lock)
	count: u32 = 0
	origin := TERRAIN_MESH.origin
	edge := TERRAIN_MESH.chunk_edge
	authored_lod := TERRAIN_MESH.lod_distance
	auto_lod := TERRAIN_MESH.auto_lod
	if edge > 0 {
		// Reset the hysteresis state when the page layout changed; chunk indices
		// are otherwise stable frame to frame.
		if layout != TERRAIN_LOD_STATE_LAYOUT {
			TERRAIN_LOD_STATE_LAYOUT = layout
			for i in 0 ..< TERRAIN_CHUNK_CAP do TERRAIN_LOD_STATE[i] = 0
		}
		lod_count := int(clamp(cfg.lod_count, 1, u32(Core.TERRAIN_MESH_LOD_COUNT)))
		lod0_distance := cfg.lod0_chunks * edge
		for ci in 0 ..< TERRAIN_MESH.chunk_count {
			chunk := &TERRAIN_MESH.chunks[ci]
			x0 := origin.x + f32(chunk.coord[0]) * edge
			z0 := origin.z + f32(chunk.coord[1]) * edge
			x1 := x0 + edge
			z1 := z0 + edge
			centre := mth.Vec3{(x0 + x1) * 0.5, (chunk.min_y + chunk.max_y) * 0.5, (z0 + z1) * 0.5}
			half := mth.Vec3{(x1 - x0) * 0.5, (chunk.max_y - chunk.min_y) * 0.5, (z1 - z0) * 0.5}
			radius := math.sqrt(half.x * half.x + half.y * half.y + half.z * half.z)
			if use_frustum && sphere_outside_frustum_cpu(centre, radius, frustum) do continue

			bmin := mth.Vec3{x0, chunk.min_y, z0}
			bmax := mth.Vec3{x1, chunk.max_y, z1}
			nearest := terrain_distance_to_aabb(eye, bmin, bmax)
			if cfg.view_distance > 0 && nearest > cfg.view_distance do continue

			lod: int
			if cfg.use_runtime && lod0_distance > 0 {
				lod = terrain_lod_with_hysteresis(
					nearest, lod0_distance, int(TERRAIN_LOD_STATE[ci]), lod_count, TERRAIN_LOD_HYSTERESIS,
				)
				// A preset may ask for fewer levels than the mesh baked.
				lod = min(lod, lod_count - 1)
				// Walk down to the nearest baked level if the upper levels were not built.
				for lod > 0 && chunk.index_count[lod] == 0 do lod -= 1
				TERRAIN_LOD_STATE[ci] = u8(lod)
			} else {
				lod = terrain_mesh_lod_for(chunk, centre, eye, authored_lod, auto_lod)
			}

			index_count := chunk.index_count[lod]
			if index_count == 0 do continue
			args[count] = GPU_Indirect_Command {
				index_count    = index_count,
				instance_count = 1,
				first_index    = chunk.first_index[lod],
				vertex_offset  = 0,
				first_instance = 0,
			}
			if bounds != nil {
				bounds[count] = Terrain_HZB_Bounds {
					min = {x0, chunk.min_y, z0, 0},
					max = {x1, chunk.max_y, z1, 0},
					}
			}
			count += 1
			if count >= TERRAIN_CHUNK_CAP do break
		}
	}
	sync.mutex_unlock(&TERRAIN_MESH.lock)

	if count > 0 {
		_ = vma.FlushAllocation(
			VULKAN_STATE.allocator,
			st.terrain_args_buffers[slot].allocation,
			0,
			vk.DeviceSize(u64(count) * u64(size_of(GPU_Indirect_Command))),
		)
		if bounds != nil {
			_ = vma.FlushAllocation(
				VULKAN_STATE.allocator,
				st.terrain_bounds_buffers[slot].allocation,
				0,
				vk.DeviceSize(u64(count) * u64(size_of(Terrain_HZB_Bounds))),
			)
		}
	}
	return count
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

// terrain_mesh_prepare_frame builds this frame's candidate indirect args and
// per-candidate bounds into the slot's host-visible buffers. It runs in the
// upload step so the culling pass can compact the candidates against the Hi-Z
// pyramid before the traditional pass draws. The draw reads these buffers
// directly when Hi-Z compaction is disabled.
terrain_mesh_prepare_frame :: proc() {
	st := &DEBUG_STATE
	slot := int(VULKAN_STATE.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return
	st.terrain_slot_draw_count[slot] = 0
	st.terrain_slot_hzb_compacted[slot] = false
	st.terrain_slot_upload_ok[slot] = false
	if !terrain_mesh_active() do return
	if st.terrain_args_mapped[slot] == nil do return

	gpu := &MODULE_STATE_VALUE.gpu
	camera_index := int(gpu.frame_active_camera)
	if camera_index < 0 || camera_index >= len(gpu.cameras.data) do return

	// Upload the slot's vertex/index pages here so the args built below and the
	// data the draw reads come from the same revision.
	if !terrain_mesh_upload_slot(slot) do return
	st.terrain_slot_upload_ok[slot] = true

	camera := &gpu.cameras.data[camera_index]
	eye := mth.Vec3{camera.eye.x, camera.eye.y, camera.eye.z}
	frustum := cpu_frustum_from_planes(camera.frustum)

	// CullingBounds freeze: hold the terrain cull frustum + eye at the frame the
	// freeze was requested so the captured visible set stays put while the camera
	// flies around it. Re-culling off the live camera is what made terrain behind
	// the frozen frustum keep appearing.
	if renderer_get_culling_debug_frozen() {
		if !TERRAIN_CULL_FROZEN {
			TERRAIN_CULL_FROZEN = true
			TERRAIN_CULL_FROZEN_EYE = eye
			TERRAIN_CULL_FROZEN_FRUSTUM = frustum
		}
		eye = TERRAIN_CULL_FROZEN_EYE
		frustum = TERRAIN_CULL_FROZEN_FRUSTUM
	} else {
		TERRAIN_CULL_FROZEN = false
	}

	count := terrain_mesh_build_commands(
		slot, eye, frustum, gpu.settings.frustum_culling,
		terrain_runtime_config(&gpu.settings), st.terrain_uploaded_layout[slot],
	)
	st.terrain_slot_draw_count[slot] = count
}

// terrain_mesh_record_hzb_cull compacts this frame's terrain candidates against
// the previous-frame Hi-Z pyramid. Runs inside the culling compute chain before
// the traditional pass; on success the draw uses vkCmdDrawIndexedIndirectCount.
@(private)
	terrain_mesh_record_hzb_cull :: proc(cmd: vk.CommandBuffer, frame: ^Frame_Context_State) -> bool {
	if cmd == {} || frame == nil do return false
	// While the CullingBounds snapshot is frozen, the terrain cull is pinned to a
	// fixed frustum; the live Hi-Z would re-cull against the moving camera and
	// undo the freeze, so bypass it and draw the candidate list directly.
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
	   st.terrain_count_buffers[slot].buffer == {} {
		return false
	}
	if count == 0 {
		st.terrain_slot_hzb_compacted[slot] = true
		return true
	}

	// Reset the draw count as a transfer op so no thread races the reset.
	vk.CmdFillBuffer(cmd, st.terrain_count_buffers[slot].buffer, 0, 4, 0)
	indirect_count_barrier(cmd, {.TRANSFER}, {.TRANSFER_WRITE}, {.COMPUTE_SHADER}, {.SHADER_READ, .SHADER_WRITE})

	pc := PC_Terrain_HZB {
		frame_global_context_buffer_addr = frame.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		source_args_addr                 = u64(st.terrain_args_buffers[slot].device_address),
		bounds_addr                      = u64(st.terrain_bounds_buffers[slot].device_address),
		dest_args_addr                   = u64(st.terrain_compact_args_buffers[slot].device_address),
		draw_count_addr                  = u64(st.terrain_count_buffers[slot].device_address),
		candidate_count                  = count,
	}
	workgroup := vulkan_compute_workgroup(CULLING_WORKGROUP_SIZE)
	groups := (count + workgroup - 1) / workgroup
	if !vulkan_culling_dispatch_terrain_hzb(cmd, &pc, int(VULKAN_STATE.frame_index), groups) {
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
	if st.terrain_index_buffers[slot].buffer == {} || st.terrain_args_buffers[slot].buffer == {} do return false

	command_count := st.terrain_slot_draw_count[slot]
	if command_count == 0 do return true

	use_count := st.terrain_slot_hzb_compacted[slot] &&
		st.terrain_compact_args_buffers[slot].buffer != {} &&
		st.terrain_count_buffers[slot].buffer != {}
	args_buffer := use_count ? st.terrain_compact_args_buffers[slot].buffer : st.terrain_args_buffers[slot].buffer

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
		vertex_buffer_addr = u64(st.mesh_buffers[slot].device_address),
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
	if use_count {
		vk.CmdDrawIndexedIndirectCount(
			cmd,
			args_buffer,
			0,
			st.terrain_count_buffers[slot].buffer,
			0,
			command_count,
			u32(size_of(GPU_Indirect_Command)),
		)
	} else {
		vk.CmdDrawIndexedIndirect(
			cmd,
			args_buffer,
			0,
			command_count,
			u32(size_of(GPU_Indirect_Command)),
		)
	}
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
	if st.terrain_index_buffers[slot].buffer == {} || st.terrain_args_buffers[slot].buffer == {} do return false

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
		vertex_buffer_addr = u64(st.mesh_buffers[slot].device_address),
		view_proj          = camera.view_proj_vulkan,
	}
	vk.CmdPushConstants(cmd, layout, {.VERTEX, .FRAGMENT}, 0, u32(size_of(PC_Terrain)), transmute([^]u8)&pc)
	vk.CmdBindIndexBuffer(cmd, st.terrain_index_buffers[slot].buffer, 0, .UINT32)
	vk.CmdDrawIndexedIndirect(
		cmd,
		st.terrain_args_buffers[slot].buffer,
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
	if st.terrain_index_buffers[slot].buffer == {} || st.terrain_args_buffers[slot].buffer == {} do return false

	// Mirror the main draw's arg source: the compacted list + GPU count when the
	// Hi-Z compaction ran, otherwise the candidate args directly.
	use_count := st.terrain_slot_hzb_compacted[slot] &&
		st.terrain_compact_args_buffers[slot].buffer != {} &&
		st.terrain_count_buffers[slot].buffer != {}
	args_buffer := use_count ? st.terrain_compact_args_buffers[slot].buffer : st.terrain_args_buffers[slot].buffer

	pipeline, layout := vulkan_pipeline_vk(st.terrain_overdraw_pipeline)
	if pipeline == {} || layout == {} do return false

	gpu := &MODULE_STATE_VALUE.gpu
	camera_index := int(gpu.frame_active_camera)
	if camera_index < 0 || camera_index >= len(gpu.cameras.data) do return false
	camera := &gpu.cameras.data[camera_index]

	vk.CmdBindPipeline(cmd, .GRAPHICS, pipeline)
	pc := PC_Terrain {
		vertex_buffer_addr = u64(st.mesh_buffers[slot].device_address),
		eye_xy             = {camera.eye.x, camera.eye.y},
		view_proj          = camera.view_proj_vulkan,
		vertex_count       = 0,
		eye_z              = camera.eye.z,
	}
	vk.CmdPushConstants(cmd, layout, {.VERTEX, .FRAGMENT}, 0, u32(size_of(PC_Terrain)), transmute([^]u8)&pc)
	vk.CmdBindIndexBuffer(cmd, st.terrain_index_buffers[slot].buffer, 0, .UINT32)
	if use_count {
		vk.CmdDrawIndexedIndirectCount(
			cmd,
			args_buffer,
			0,
			st.terrain_count_buffers[slot].buffer,
			0,
			command_count,
			u32(size_of(GPU_Indirect_Command)),
		)
	} else {
		vk.CmdDrawIndexedIndirect(
			cmd,
			args_buffer,
			0,
			command_count,
			u32(size_of(GPU_Indirect_Command)),
		)
	}
	return true
}
