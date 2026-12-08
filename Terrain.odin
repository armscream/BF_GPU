// BF_GPU/Terrain.odin
//
// Indexed terrain mega mesh. The editor publishes one shared vertex/index
// buffer plus per-chunk index ranges; the renderer derives each chunk's XZ
// bounds, selects a pre-baked LOD from camera distance and writes one indirect
// command per visible chunk. All visible chunks are drawn with a single
// vkCmdDrawIndexedIndirect. Unlike the old overlay mesh path, the terrain is
// only re-uploaded when its revision changes.

package BF_GPU

import "core:log"
import "core:math"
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

// terrain_mesh_build_commands culls chunks and writes the indirect args. The
// renderer issues one vkCmdDrawIndexedIndirect over the returned count.
@(private)
terrain_mesh_build_commands :: proc(slot: int, eye: mth.Vec3, frustum: Cpu_Frustum, use_frustum: bool) -> u32 {
	st := &DEBUG_STATE
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT || st.terrain_args_mapped[slot] == nil {
		return 0
	}
	args := cast([^]GPU_Indirect_Command)st.terrain_args_mapped[slot]

	sync.mutex_lock(&TERRAIN_MESH.lock)
	count: u32 = 0
	origin := TERRAIN_MESH.origin
	edge := TERRAIN_MESH.chunk_edge
	lod_distance := TERRAIN_MESH.lod_distance
	auto_lod := TERRAIN_MESH.auto_lod
	if edge > 0 {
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

			lod := terrain_mesh_lod_for(chunk, centre, eye, lod_distance, auto_lod)
			index_count := chunk.index_count[lod]
			if index_count == 0 do continue
			args[count] = GPU_Indirect_Command {
				index_count    = index_count,
				instance_count = 1,
				first_index    = chunk.first_index[lod],
				vertex_offset  = 0,
				first_instance = 0,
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

// terrain_mesh_record draws the mega mesh. It uploads the revision, builds the
// indirect args, binds the shared index buffer and issues one draw.
@(private)
terrain_mesh_record_indirect :: proc(cmd: vk.CommandBuffer) -> bool {
	st := &DEBUG_STATE
	slot := int(VULKAN_STATE.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false
	if !terrain_mesh_upload_slot(slot) do return false
	if st.terrain_index_buffers[slot].buffer == {} || st.terrain_args_buffers[slot].buffer == {} do return false

	gpu := &MODULE_STATE_VALUE.gpu
	camera_index := int(gpu.frame_active_camera)
	if camera_index < 0 || camera_index >= len(gpu.cameras.data) do return false
	camera := &gpu.cameras.data[camera_index]
	eye := mth.Vec3{camera.eye.x, camera.eye.y, camera.eye.z}
	frustum := cpu_frustum_from_planes(camera.frustum)
	command_count := terrain_mesh_build_commands(slot, eye, frustum, gpu.settings.frustum_culling)
	st.terrain_slot_draw_count[slot] = command_count
	if command_count == 0 do return true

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
	if st.terrain_index_buffers[slot].buffer == {} || st.terrain_args_buffers[slot].buffer == {} do return false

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
	vk.CmdDrawIndexedIndirect(
		cmd,
		st.terrain_args_buffers[slot].buffer,
		0,
		command_count,
		u32(size_of(GPU_Indirect_Command)),
	)
	return true
}
