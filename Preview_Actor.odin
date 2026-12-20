// BF_GPU/Preview_Actor.odin
//
// Renderer-owned preview actors for editor viewports (section 3.8). A preview
// actor is an ECS entity that never belongs to a chunk/MapDB and never shows up
// in map extraction. It resolves its cooked model/skeleton/clips through the
// shared asset database, drives the same Animation_Service_ABI as live
// entities, and owns a compact GPU skinning palette consumed by the preview
// render pass.
//
// The pose is evaluated into per-joint matrices on the CPU (mirroring
// SkinPalette.comp's clip sampling / hierarchy composition); vertices are
// skinned on the GPU in the preview vertex shader. No map state or per-frame
// CPU vertex skinning is involved.

package BF_GPU

import "base:runtime"
import "core:fmt"
import "core:log"
import "core:mem"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strings"
import "core:sync"
import vk "vendor:vulkan"
import vma "../../dependencies/odin-vma"

import Core "../../Core"
import CoreEditor "../../Core/Editor"
import mth "../../Core/BF_Math"
import ECS "../BF_ECS"
import formats "../../Shared/Asset_Formats"

PREVIEW_TEXTURE_ID_BASE :: u32(0x6000_0000)

// Preview_Skin_Vertex is the preview pipeline's interleaved vertex format.
// Location 0/1/2/3 = position, normal, joint indices (f32), weights.
Preview_Skin_Vertex :: struct {
	pos:     [3]f32,
	normal:  [3]f32,
	joints:  [4]f32,
	weights: [4]f32,
}

Preview_Actor :: struct {
	handle:          CoreEditor.Preview_Actor_Handle,
	allocator:       runtime.Allocator,
	alive:           bool,
	entity:          ECS.Entity,
	entity_handle:   Core.Entity_Handle,

	model_source:    string,
	skeleton_source: string,
	transform:       [16]f32,
	visible:         bool,

	// Parsed CPU payload (owned by `allocator`).
	ready:           bool,
	mesh_skinned:    bool,
	vertices:        [dynamic]Preview_Skin_Vertex,
	indices:         [dynamic]u32,
	bounds_min:      [3]f32,
	bounds_max:      [3]f32,
	has_bounds:      bool,

	skeleton_id:     u64,
	skeleton:        Skin_Model_Source,
	inverse_bind:    []mth.Mat4,
	clips:           [dynamic]Skin_Clip,

	// Shared animation state.
	playback:        Skin_Playback,
	look_at:         Look_At_State,

	// GPU resources (owned by the render thread).
	cpu_generation:  u64,
	gpu_generation:  u64,
	vertex_buffer:   Vulkan_Buffer,
	index_buffer:    Vulkan_Buffer,
	index_count:     u32,
	palette_buffer:  Vulkan_Buffer,
	palette_mapped:  rawptr,
	palette_joints:  int,
	scratch_locals:  []mth.Mat4,
	scratch_globals: []mth.Mat4,
}

Preview_State :: struct {
	lock:              sync.Mutex,
	allocator:         runtime.Allocator,
	allocator_ready:   bool,
	next_actor:        u64,
	next_viewport:     u64,
	next_texture:      u32,
	actors:            [dynamic]^Preview_Actor,
	viewports:         [dynamic]^Preview_Viewport,
	retired_gpu:       [dynamic]^Preview_Actor,
	retired_viewports: [dynamic]^Preview_Viewport,
}

PREVIEW_STATE: Preview_State

// preview_state_ensure_init sets the persistent allocator once. Caller holds
// the state lock (or calls from module_register before any thread exists).
preview_state_ensure_init :: proc(allocator: runtime.Allocator) {
	if PREVIEW_STATE.allocator_ready do return
	PREVIEW_STATE.allocator = allocator
	PREVIEW_STATE.allocator_ready = true
	PREVIEW_STATE.actors = make([dynamic]^Preview_Actor, 0, 8, allocator)
	PREVIEW_STATE.viewports = make([dynamic]^Preview_Viewport, 0, 4, allocator)
	PREVIEW_STATE.retired_gpu = make([dynamic]^Preview_Actor, 0, 4, allocator)
	PREVIEW_STATE.retired_viewports = make([dynamic]^Preview_Viewport, 0, 4, allocator)
}

preview_state_lock :: proc() {
	sync.mutex_lock(&PREVIEW_STATE.lock)
	if !PREVIEW_STATE.allocator_ready {
		preview_state_ensure_init(context.allocator)
	}
}

preview_state_unlock :: proc() {
	sync.mutex_unlock(&PREVIEW_STATE.lock)
}

@(private)
preview_now :: proc() -> f32 {
	return gpu_skin_now(&BF_GPU_STATE.module.gpu)
}

@(private)
preview_actor_find_unlocked :: proc(handle: CoreEditor.Preview_Actor_Handle) -> ^Preview_Actor {
	if handle == CoreEditor.PREVIEW_ACTOR_HANDLE_INVALID do return nil
	for actor in PREVIEW_STATE.actors {
		if actor != nil && actor.alive && actor.handle == handle do return actor
	}
	return nil
}

@(private)
preview_actor_from_entity_unlocked :: proc(entity: ECS.Entity) -> ^Preview_Actor {
	if entity == ECS.ENTITY_INVALID do return nil
	for actor in PREVIEW_STATE.actors {
		if actor != nil && actor.alive && actor.entity == entity do return actor
	}
	return nil
}

// preview_actor_from_handle is the shared lookup used by the animation service
// provider so preview entities and live entities go through one handle space.
@(private)
preview_actor_from_handle :: proc(handle: Core.Entity_Handle) -> (actor: ^Preview_Actor, locked: bool) {
	if handle == Core.ENTITY_HANDLE_INVALID do return nil, false
	entity := entity_from_handle(handle)
	if entity == ECS.ENTITY_INVALID do return nil, false
	preview_state_lock()
	if a := preview_actor_from_entity_unlocked(entity); a != nil {
		return a, true
	}
	preview_state_unlock()
	return nil, false
}

preview_actor_unlock :: proc() {
	preview_state_unlock()
}

// --- file / asset helpers ---------------------------------------------------

@(private)
preview_asset_root :: proc() -> string {
	if loader := &BF_GPU_STATE.module.asset_loader; loader.initialized && len(loader.root) > 0 {
		return loader.root
	}
	return BF_GPU_STATE.module.asset_root
}

@(private)
preview_read_asset :: proc(source: string, allocator: runtime.Allocator) -> ([]u8, bool) {
	if len(source) == 0 || !Core.asset_source_is_safe(source) do return nil, false
	path := source
	owned_path := false
	if root := preview_asset_root(); len(root) > 0 {
		joined, err := filepath.join({root, source}, allocator)
		if err != nil do return nil, false
		path = joined
		owned_path = true
	}
	defer if owned_path do delete(path, allocator)
	data, err := os.read_entire_file(path, allocator)
	if err != nil do return nil, false
	return data, true
}

@(private)
preview_request_asset :: proc(type: Core.Asset_Type, source: string) -> Core.Asset_ID {
	db := BF_GPU_STATE.module.asset_db
	if !Core.asset_db_is_valid(db) do return Core.ASSET_INVALID
	asset := Core.asset_find(db, type, source)
	if asset == Core.ASSET_INVALID do asset = Core.asset_intern(db, type, source)
	if asset != Core.ASSET_INVALID do _ = Core.asset_request(db, asset)
	return asset
}

@(private)
preview_transform_matrix :: proc(actor: ^Preview_Actor) -> mth.Mat4 {
	m := mth.Mat4(actor.transform)
	// A zero-initialised descriptor is the common default; treat it as identity
	// instead of collapsing the actor to a singular matrix.
	zero := true
	for v in m {
		if v != 0 {
			zero = false
			break
		}
	}
	if zero do return mth.MAT4_IDENTITY
	return m
}

// --- parsing ----------------------------------------------------------------

@(private)
preview_actor_free_assets :: proc(actor: ^Preview_Actor) {
	if actor == nil do return
	a := actor.allocator
	delete(actor.vertices)
	delete(actor.indices)
	actor.vertices = {}
	actor.indices = {}
	actor.ready = false
	actor.mesh_skinned = false
	actor.has_bounds = false

	// Skin_Model_Source owns its strings and slices.
	for name in actor.skeleton.joint_names do if len(name) > 0 do delete(name, a)
	for alias in actor.skeleton.joint_aliases do if len(alias) > 0 do delete(alias, a)
	delete(actor.skeleton.joint_names)
	delete(actor.skeleton.joint_aliases)
	if actor.skeleton.sockets != nil do skin_source_sockets_destroy(actor.skeleton.sockets, a)
	delete(actor.skeleton.joint_parent)
	delete(actor.skeleton.rest)
	actor.skeleton = {}

	delete(actor.inverse_bind)
	actor.inverse_bind = nil

	for &clip in actor.clips {
		if len(clip.name) > 0 do delete(clip.name, a)
		delete(clip.cpu_frames, a)
	}
	delete(actor.clips)
	actor.clips = {}
	actor.skeleton_id = 0

	delete(actor.scratch_locals)
	delete(actor.scratch_globals)
	actor.scratch_locals = nil
	actor.scratch_globals = nil
}

@(private)
preview_bounds_expand :: proc(min_out, max_out: ^[3]f32, p: [3]f32) {
	for i in 0 ..< 3 {
		if p[i] < min_out[i] do min_out[i] = p[i]
		if p[i] > max_out[i] do max_out[i] = p[i]
	}
}

// preview_append_bmesh decodes one submesh of a parsed .bmesh into the actor's
// interleaved preview vertex/index buffers. LOD0 is used; previews do not need
// the full LOD chain.
@(private)
preview_append_bmesh :: proc(
	actor: ^Preview_Actor,
	view: ^formats.Bmesh_View,
	submesh_index: u32,
	bounds_min, bounds_max: ^[3]f32,
) -> bool {
	if actor == nil || view == nil || !view.has_dequant do return false
	if len(view.gpu_positions) == 0 || len(view.gpu_attributes) == 0 do return false

	sub: formats.BMESH_Submesh_Header
	if len(view.submeshes) > 0 {
		idx := int(submesh_index)
		if idx < 0 || idx >= len(view.submeshes) do idx = 0
		sub = view.submeshes[idx]
	} else {
		stride := int(formats.bmesh_index_stride(view))
		sub = formats.BMESH_Submesh_Header {
			vertex_offset = 0,
			vertex_count  = view.info.vertex_count,
			index_offset  = 0,
			index_count   = u32(len(view.indices) / max(stride, 1)),
		}
	}

	index_count := int(sub.index_count)
	index_byte_offset := int(sub.index_offset)
	// Prefer the submesh's LOD0 entry when the LOD chain is cooked.
	if len(view.lods) > 0 {
		lod_idx := 0
		if len(view.submeshes) > 0 {
			sidx := int(submesh_index)
			if sidx >= len(view.submeshes) do sidx = 0
			lod_idx = int(view.submeshes[sidx].lod_offset)
			if lod_idx <= 0 && len(view.submeshes) > 1 do lod_idx = 0
		}
		if lod_idx >= 0 && lod_idx < len(view.lods) {
			entry := view.lods[lod_idx]
			index_byte_offset = int(entry.index_offset)
			index_count = int(entry.index_count)
		}
	}
	stride := int(formats.bmesh_index_stride(view))
	if stride <= 0 do stride = 2
	if index_count <= 0 {
		index_count = len(view.indices) / stride - index_byte_offset / stride
	}
	if index_byte_offset < 0 || index_count <= 0 do return false
	if index_byte_offset + index_count * stride > len(view.indices) do return false

	// Per-submesh dequant selector matches Asset_Loader's model_slot_bind_submesh.
	dq := view.dequant
	if len(view.dequants) > 0 {
		didx := int(submesh_index)
		if didx < 0 || didx >= len(view.dequants) do didx = len(view.dequants) - 1
		dq = view.dequants[didx]
	}

	pos_count := len(view.gpu_positions) / size_of(Gpu_Vertex_Position)
	attr_count := len(view.gpu_attributes) / size_of(Gpu_Vertex_Attributes)
	pos := cast([^]Gpu_Vertex_Position)raw_data(view.gpu_positions)
	attr := cast([^]Gpu_Vertex_Attributes)raw_data(view.gpu_attributes)

	has_skin := formats.bmesh_has_skin(view)
	packed_skin := formats.bmesh_skin_is_packed(view)
	packed_idx := formats.bmesh_skin_indices(view)
	packed_w := formats.bmesh_skin_weights(view)
	wide_idx := formats.bmesh_skin_indices_wide(view)
	wide_w := formats.bmesh_skin_weights_wide(view)

	vertex_base := len(actor.vertices)
	src_v0 := int(sub.vertex_offset)
	vcount := int(sub.vertex_count)
	if src_v0 < 0 || vcount <= 0 do return false
	if src_v0 + vcount > pos_count || src_v0 + vcount > attr_count do return false

	for v in 0 ..< vcount {
		src := src_v0 + v
		p := decode_packed_position(pos[src], dq)
		n := decode_oct_normal(attr[src])
		joints: [4]f32
		weights := [4]f32{1, 0, 0, 0}
		if has_skin {
			if packed_skin {
				if src < len(packed_idx) && src < len(packed_w) {
					idx4 := formats.skin_unpack_indices(packed_idx[src].indices)
					w4 := formats.skin_unpack_weights(packed_w[src].weights)
					for k in 0 ..< 4 {
						joints[k] = f32(idx4[k])
						weights[k] = w4[k]
					}
				}
			} else {
				if src < len(wide_idx) && src < len(wide_w) {
					for k in 0 ..< 4 {
						joints[k] = f32(wide_idx[src].indices[k])
						weights[k] = wide_w[src].weights[k]
					}
				}
			}
		}
		append(&actor.vertices, Preview_Skin_Vertex {
			pos     = p,
			normal  = n,
			joints  = joints,
			weights = weights,
		})
		preview_bounds_expand(bounds_min, bounds_max, p)
	}

	base_vertex := u32(vertex_base)
	src_indices_bytes := view.indices[index_byte_offset:]
	if stride == 2 {
		src := cast([^]u16)raw_data(src_indices_bytes)
		for i in 0 ..< index_count {
			idx := u32(src[i])
			if int(idx) < src_v0 || int(idx) >= src_v0 + vcount do continue
			append(&actor.indices, base_vertex + (idx - u32(src_v0)))
		}
	} else {
		src := cast([^]u32)raw_data(src_indices_bytes)
		for i in 0 ..< index_count {
			idx := src[i]
			if int(idx) < src_v0 || int(idx) >= src_v0 + vcount do continue
			append(&actor.indices, base_vertex + (idx - u32(src_v0)))
		}
	}
	return true
}

@(private)
preview_actor_parse_geometry :: proc(actor: ^Preview_Actor) -> bool {
	if actor == nil || len(actor.model_source) == 0 do return false
	a := actor.allocator

	file_source, cell_index := split_model_cell_source(actor.model_source)
	file_data, read_ok := preview_read_asset(file_source, a)
	if !read_ok {
		log.warnf("[BF_GPU] preview actor: could not read model %q", actor.model_source)
		return false
	}
	defer delete(file_data, a)

	view, parsed := formats.bmodel_view_parse(file_data, a)
	if !parsed {
		log.warnf("[BF_GPU] preview actor: %q is not a valid .bmodel", actor.model_source)
		return false
	}
	defer formats.bmodel_view_destroy(&view)

	if len(view.models) == 0 do return false
	if int(cell_index) >= len(view.models) do return false
	model := view.models[cell_index]

	if len(actor.skeleton_source) == 0 {
		skel := formats.bmodel_skeleton_source(&view, int(cell_index))
		if len(skel) > 0 do actor.skeleton_source = strings.clone(skel, a)
	}
	if len(actor.skeleton_source) > 0 {
		preview_request_asset(.Skeleton, actor.skeleton_source)
	}
	preview_request_asset(.Model, actor.model_source)

	min := [3]f32{1e30, 1e30, 1e30}
	max := [3]f32{-1e30, -1e30, -1e30}
	for entry in view.meshes[int(model.mesh_offset):][:int(model.mesh_count)] {
		mesh_source := formats.bmodel_mesh_source(&view, entry)
		mesh_data, mesh_ok := preview_read_asset(mesh_source, a)
		if !mesh_ok do continue
		mesh_view, mesh_parsed := formats.bmesh_view_parse(mesh_data, a)
		if !mesh_parsed {
			delete(mesh_data, a)
			continue
		}
		_ = preview_append_bmesh(actor, &mesh_view, entry.slot, &min, &max)
		formats.bmesh_view_destroy(&mesh_view)
		delete(mesh_data, a)
	}

	actor.has_bounds = len(actor.vertices) > 0
	if actor.has_bounds {
		actor.bounds_min = min
		actor.bounds_max = max
		actor.ready = true
	}
	return actor.ready
}

@(private)
preview_actor_parse_skeleton :: proc(actor: ^Preview_Actor) -> bool {
	if actor == nil || len(actor.skeleton_source) == 0 do return false
	a := actor.allocator
	data, read_ok := preview_read_asset(actor.skeleton_source, a)
	if !read_ok {
		// Older .bmodel files name the skeleton under meshes/; the cooked layout
		// moved skeletons to skeletons/.
		base := filepath.base(actor.skeleton_source)
		alt := fmt.tprintf("skeletons/%s", base)
		if alt_data, alt_ok := preview_read_asset(alt, a); alt_ok {
			delete(actor.skeleton_source, a)
			actor.skeleton_source = strings.clone(alt, a)
			data = alt_data
			read_ok = true
		}
	}
	if !read_ok {
		log.warnf("[BF_GPU] preview actor: could not read skeleton %q", actor.skeleton_source)
		return false
	}
	defer delete(data, a)
	skel, parsed := formats.bsk_view_parse(data, a)
	if !parsed {
		log.warnf("[BF_GPU] preview actor: invalid skeleton %q", actor.skeleton_source)
		return false
	}
	defer formats.bsk_view_destroy(&skel)

	joint_count := int(skel.header.joint_count)
	if joint_count <= 0 do return false
	actor.skeleton_id = skel.header.skeleton_id

	src := Skin_Model_Source {
		joint_parent  = make([]u32, joint_count, a),
		rest          = make([]Gpu_Clip_Frame, joint_count, a),
		joint_names   = make([]string, joint_count, a),
		joint_aliases = make([]string, joint_count, a),
	}
	for i in 0 ..< joint_count {
		src.joint_parent[i] = formats.BSK_JOINT_ROOT
		if i < len(skel.joints) do src.joint_parent[i] = skel.joints[i].parent
		if i < len(skel.local) {
			local := skel.local[i]
			src.rest[i] = Gpu_Clip_Frame {
				position = {local.position[0], local.position[1], local.position[2], 0},
				rotation = local.rotation,
				scale    = {local.scale[0], local.scale[1], local.scale[2], 0},
			}
		} else {
			src.rest[i] = Gpu_Clip_Frame{rotation = {0, 0, 0, 1}, scale = {1, 1, 1, 0}}
		}
		if name := formats.bsk_joint_name(&skel, i); len(name) > 0 {
			src.joint_names[i] = strings.clone(name, a)
		}
		if alias := formats.bsk_joint_alias(&skel, i); len(alias) > 0 {
			src.joint_aliases[i] = strings.clone(alias, a)
		}
	}
	actor.skeleton = src

	actor.inverse_bind = make([]mth.Mat4, joint_count, a)
	for ib, i in skel.inverse_bind {
		if i >= joint_count do break
		m := mth.MAT4_IDENTITY
		for k in 0 ..< 16 do m[k] = ib.m[k]
		actor.inverse_bind[i] = m
	}

	actor.scratch_locals = make([]mth.Mat4, joint_count, a)
	actor.scratch_globals = make([]mth.Mat4, joint_count, a)
	return true
}

@(private)
preview_actor_load_clips :: proc(actor: ^Preview_Actor) {
	if actor == nil || actor.skeleton_id == 0 do return
	a := actor.allocator
	joint_count := len(actor.skeleton.rest)
	if joint_count <= 0 do return

	root := preview_asset_root()
	dir := "animations"
	owned_dir := false
	if len(root) > 0 {
		joined, err := filepath.join({root, "animations"}, a)
		if err != nil do return
		dir = joined
		owned_dir = true
	}
	defer if owned_dir do delete(dir, a)

	entries, read_err := os.read_directory_by_path(dir, -1, a)
	if read_err != nil do return
	defer {
		for entry in entries do os.file_info_delete(entry, a)
		delete(entries, a)
	}

	for entry in entries {
		if entry.type != .Regular do continue
		if !strings.equal_fold(os.ext(entry.name), ".bANIM") do continue
		path, join_err := filepath.join({dir, entry.name}, a)
		if join_err != nil do continue
		file_data, file_err := os.read_entire_file(path, a)
		if file_err != nil {
			delete(path, a)
			continue
		}
		view, parsed := formats.banim_view_parse(file_data, a)
		if !parsed {
			delete(file_data, a)
			delete(path, a)
			continue
		}
		frame_count := int(view.header.frame_count)
		if view.header.skeleton_id != actor.skeleton_id ||
		   int(view.header.joint_count) != joint_count ||
		   frame_count <= 0 || len(view.frames) < frame_count * joint_count {
			formats.banim_view_destroy(&view)
			delete(file_data, a)
			delete(path, a)
			continue
		}

		frame_total := frame_count * joint_count
		cpu_frames := make([]Gpu_Clip_Frame, frame_total, a)
		for i in 0 ..< frame_total {
			s := view.frames[i]
			cpu_frames[i] = Gpu_Clip_Frame {
				position = {s.position[0], s.position[1], s.position[2], 0},
				rotation = s.rotation,
				scale    = {s.scale[0], s.scale[1], s.scale[2], 0},
			}
		}

		// Intern/request the clip asset so the loader can share residency.
		clip_source := fmt.tprintf("animations/%s", entry.name)
		preview_request_asset(.Animation, clip_source)

		append(&actor.clips, Skin_Clip {
			name        = strings.clone(formats.banim_name(&view), a),
			cpu_frames  = cpu_frames,
			frame_count = u32(frame_count),
			sample_rate = view.header.sample_rate,
			duration    = view.header.duration,
			loop        = 1,
		})
		formats.banim_view_destroy(&view)
		delete(file_data, a)
		delete(path, a)
	}

	slice.sort_by(actor.clips[:], proc(a, b: Skin_Clip) -> bool {
		return strings.compare(a.name, b.name) < 0
	})
}

@(private)
preview_actor_parse_all :: proc(actor: ^Preview_Actor) {
	if actor == nil do return
	preview_actor_free_assets(actor)
	_ = preview_actor_parse_geometry(actor)
	if actor.ready {
		if preview_actor_parse_skeleton(actor) {
			// Use the skin tables only when the mesh actually carried weights.
			for &v in actor.vertices {
				if v.weights[0] > 0 || v.weights[1] > 0 ||
				   v.weights[2] > 0 || v.weights[3] > 0 {
					actor.mesh_skinned = true
					break
				}
			}
			preview_actor_load_clips(actor)
		}
	}
	now := preview_now()
	actor.playback = gpu_skin_default_playback(now)
	actor.look_at = {}
	if len(actor.clips) > 0 {
		for i in 0 ..< SKIN_MAX_BLEND_CLIPS do actor.playback.start[i] = now
	}
	actor.cpu_generation += 1
}

// --- GPU resources (render thread) ------------------------------------------

@(private)
preview_actor_destroy_gpu :: proc(actor: ^Preview_Actor) {
	if actor == nil do return
	if actor.palette_mapped != nil && actor.palette_buffer.buffer != {} {
		vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, actor.palette_buffer.allocation)
	}
	actor.palette_mapped = nil
	if actor.palette_buffer.buffer != {} do vulkan_destroy_buffer_now(&actor.palette_buffer)
	if actor.vertex_buffer.buffer != {} do vulkan_destroy_buffer_now(&actor.vertex_buffer)
	if actor.index_buffer.buffer != {} do vulkan_destroy_buffer_now(&actor.index_buffer)
	actor.palette_joints = 0
	actor.index_count = 0
	actor.gpu_generation = 0
}

@(private)
preview_actor_create_upload_buffer :: proc(
	buffer: ^Vulkan_Buffer,
	bytes: []u8,
	usage: vk.BufferUsageFlags,
) -> bool {
	if len(bytes) == 0 do return false
	b, ok := vulkan_create_buffer(vk.DeviceSize(len(bytes)), usage, .CPU_TO_GPU)
	if !ok do return false
	mapped: rawptr
	if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, b.allocation, &mapped) != .SUCCESS {
		vulkan_destroy_buffer_now(&b)
		return false
	}
	mem.copy(mapped, raw_data(bytes), len(bytes))
	_ = vma.FlushAllocation(BF_GPU_STATE.vulkan.allocator, b.allocation, 0, vk.DeviceSize(len(bytes)))
	vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, b.allocation)
	buffer^ = b
	return true
}

@(private)
preview_actor_sync_gpu :: proc(actor: ^Preview_Actor) -> bool {
	if actor == nil do return false
	if actor.gpu_generation == actor.cpu_generation && actor.vertex_buffer.buffer != {} {
		return true
	}
	// Replacing GPU buffers requires prior submissions to finish reading them.
	if actor.vertex_buffer.buffer != {} || actor.index_buffer.buffer != {} || actor.palette_buffer.buffer != {} {
		_ = vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)
		preview_actor_destroy_gpu(actor)
	}
	actor.gpu_generation = actor.cpu_generation
	if !actor.ready || len(actor.vertices) == 0 || len(actor.indices) == 0 do return false

	vbytes := mem.slice_to_bytes(actor.vertices[:])
	ibytes := mem.slice_to_bytes(actor.indices[:])
	if !preview_actor_create_upload_buffer(
		&actor.vertex_buffer, vbytes, {.VERTEX_BUFFER},
	) {
		return false
	}
	if !preview_actor_create_upload_buffer(
		&actor.index_buffer, ibytes, {.INDEX_BUFFER},
	) {
		preview_actor_destroy_gpu(actor)
		return false
	}
	actor.index_count = u32(len(actor.indices))

	joints := 1
	if len(actor.skeleton.rest) > 0 && actor.mesh_skinned {
		joints = len(actor.skeleton.rest)
	}
	palette_bytes := vk.DeviceSize(joints * size_of(mth.Mat4))
	b, ok := vulkan_create_buffer(
		palette_bytes,
		{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
		.CPU_TO_GPU,
	)
	if !ok {
		preview_actor_destroy_gpu(actor)
		return false
	}
	mapped: rawptr
	if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, b.allocation, &mapped) != .SUCCESS {
		vulkan_destroy_buffer_now(&b)
		preview_actor_destroy_gpu(actor)
		return false
	}
	actor.palette_buffer = b
	actor.palette_mapped = mapped
	actor.palette_joints = joints
	return true
}

// --- pose / palette evaluation ----------------------------------------------

@(private)
preview_actor_eval_palette :: proc(actor: ^Preview_Actor) -> bool {
	if actor == nil || actor.palette_mapped == nil || actor.palette_joints <= 0 do return false
	out := cast([^]mth.Mat4)actor.palette_mapped
	world := preview_transform_matrix(actor)

	if !actor.mesh_skinned || len(actor.skeleton.rest) == 0 || len(actor.inverse_bind) == 0 {
		out[0] = world
		_ = vma.FlushAllocation(
			BF_GPU_STATE.vulkan.allocator,
			actor.palette_buffer.allocation,
			0,
			vk.DeviceSize(size_of(mth.Mat4)),
		)
		return true
	}

	joint_count := min(len(actor.skeleton.rest), actor.palette_joints)
	if joint_count <= 0 do return false
	if len(actor.scratch_locals) < joint_count || len(actor.scratch_globals) < joint_count do return false

	now := preview_now()
	gpu := &BF_GPU_STATE.module.gpu
	slots, rate := socket_resolve_slots(gpu, actor.entity, actor.playback)
	overrides: Look_At_Overrides
	has_overrides := false
	if actor.look_at.active && actor.look_at.weight > 0 {
		local_dir := look_at_model_direction(world, actor.look_at.direction)
		overrides = look_at_compute_overrides(
			&actor.skeleton,
			actor.clips[:],
			slots[:],
			rate,
			now,
			joint_count,
			local_dir,
			actor.look_at.weight,
		)
		has_overrides = overrides.count > 0
	}
	override_ptr := has_overrides ? &overrides : nil
	for j in 0 ..< joint_count {
		actor.scratch_locals[j] = socket_blended_local(
			&actor.skeleton,
			actor.clips[:],
			slots[:],
			rate,
			now,
			j,
			joint_count,
			override_ptr,
		)
	}

	// Compose the parent chain per joint (parents may not be ordered).
	visited: [256]bool
	if joint_count > len(visited) do return false
	for j in 0 ..< joint_count do visited[j] = false
	for j in 0 ..< joint_count {
		if visited[j] do continue
		chain: [256]int
		count := 0
		cur := j
		for count < len(chain) && cur >= 0 && cur < joint_count && !visited[cur] {
			chain[count] = cur
			count += 1
			parent := actor.skeleton.joint_parent[cur]
			if parent == formats.BSK_JOINT_ROOT || int(parent) >= joint_count || int(parent) == cur {
				cur = -1
				break
			}
			cur = int(parent)
		}
		for i := count - 1; i >= 0; i -= 1 {
			joint := chain[i]
			parent := actor.skeleton.joint_parent[joint]
			local := actor.scratch_locals[joint]
			if parent == formats.BSK_JOINT_ROOT || int(parent) >= joint_count || int(parent) == joint {
				actor.scratch_globals[joint] = local
			} else if visited[int(parent)] {
				actor.scratch_globals[joint] = mat4_mul(actor.scratch_globals[int(parent)], local)
			} else {
				actor.scratch_globals[joint] = local
			}
			visited[joint] = true
		}
	}

	for j in 0 ..< joint_count {
		global := actor.scratch_globals[j]
		ib := actor.inverse_bind[j]
		skin := mat4_mul(global, ib)
		out[j] = mat4_mul(world, skin)
	}
	_ = vma.FlushAllocation(
		BF_GPU_STATE.vulkan.allocator,
		actor.palette_buffer.allocation,
		0,
		vk.DeviceSize(joint_count * size_of(mth.Mat4)),
	)
	return true
}

// --- animation service bridge ----------------------------------------------

@(private)
preview_actor_find_clip :: proc(actor: ^Preview_Actor, name: string) -> (u32, bool) {
	if actor == nil || len(name) == 0 do return 0, false
	for &clip, i in actor.clips {
		if strings.equal_fold(clip.name, name) do return u32(i), true
	}
	return 0, false
}

@(private)
preview_actor_play_clip :: proc(actor: ^Preview_Actor, desc: ^Core.Animation_Playback_Desc) -> bool {
	if actor == nil || desc == nil || len(desc.clip) == 0 do return false
	clip_index, found := preview_actor_find_clip(actor, desc.clip)
	if !found do return false
	now := preview_now()
	speed := desc.speed > 0 ? desc.speed : 1
	start_time := max(desc.start_time, f32(0))
	start := now - start_time / speed
	old_hidden := actor.playback.hidden_joints
	actor.playback = Skin_Playback {
		clip_index    = {clip_index, 0, 0, 0},
		weight        = {1, 0, 0, 0},
		start         = {start, start, start, start},
		play_rate     = speed,
		hidden_joints = old_hidden,
	}
	return true
}

@(private)
preview_actor_set_time :: proc(actor: ^Preview_Actor, seconds: f32) -> bool {
	if actor == nil do return false
	pb := actor.playback
	rate := pb.play_rate
	if rate == 0 do rate = pb.paused_rate
	if rate == 0 do rate = 1
	start := preview_now() - max(seconds, f32(0)) / rate
	for i in 0 ..< SKIN_MAX_BLEND_CLIPS {
		if pb.weight[i] > 0 do pb.start[i] = start
	}
	actor.playback = pb
	return true
}

@(private)
preview_actor_pause :: proc(actor: ^Preview_Actor, paused: bool) -> bool {
	if actor == nil do return false
	pb := actor.playback
	if paused {
		if pb.play_rate > 0 {
			pb.paused_rate = pb.play_rate
			pb.play_rate = 0
		} else if pb.paused_rate <= 0 {
			pb.paused_rate = 1
		}
	} else if pb.play_rate == 0 {
		pb.play_rate = pb.paused_rate > 0 ? pb.paused_rate : 1
		pb.paused_rate = 0
	}
	actor.playback = pb
	return true
}

@(private)
preview_actor_set_speed :: proc(actor: ^Preview_Actor, speed: f32) -> bool {
	if actor == nil do return false
	pb := actor.playback
	if speed <= 0 {
		if pb.play_rate > 0 do pb.paused_rate = pb.play_rate
		pb.play_rate = 0
	} else {
		pb.play_rate = speed
		pb.paused_rate = 0
	}
	actor.playback = pb
	return true
}

@(private)
preview_actor_blend_clips :: proc(
	actor: ^Preview_Actor,
	samples: [^]Core.Animation_Clip_Sample,
	count: u32,
	speed: f32,
) -> bool {
	if actor == nil || samples == nil || count == 0 || count > u32(SKIN_MAX_BLEND_CLIPS) {
		return false
	}
	now := preview_now()
	rate := speed > 0 ? speed : 1
	pb := Skin_Playback {
		play_rate     = rate,
		hidden_joints = actor.playback.hidden_joints,
	}
	for i in 0 ..< int(count) {
		s := samples[i]
		clip_index, found := preview_actor_find_clip(actor, s.clip)
		if !found do return false
		pb.clip_index[i] = clip_index
		pb.weight[i] = s.weight
		pb.start[i] = now
	}
	actor.playback = pb
	return true
}

@(private)
preview_actor_set_hidden_bones :: proc(actor: ^Preview_Actor, bones: []string) -> bool {
	if actor == nil do return false
	pb := actor.playback
	pb.hidden_joints = skin_no_hidden_joints()
	if len(bones) == 0 {
		actor.playback = pb
		return true
	}
	count := 0
	for bone in bones {
		if count >= SKIN_MAX_HIDDEN_BONES do break
		if len(bone) == 0 do continue
		found := false
		for name, i in actor.skeleton.joint_names {
			if strings.equal_fold(name, bone) {
				pb.hidden_joints[count] = u32(i)
				count += 1
				found = true
				break
			}
		}
		if found do continue
		for alias, i in actor.skeleton.joint_aliases {
			if strings.equal_fold(alias, bone) {
				pb.hidden_joints[count] = u32(i)
				count += 1
				break
			}
		}
	}
	if count == 0 do return false
	actor.playback = pb
	return true
}

@(private)
preview_actor_set_look_at :: proc(actor: ^Preview_Actor, direction: [3]f32, weight: f32) -> bool {
	if actor == nil do return false
	if weight <= 0 || (direction[0] == 0 && direction[1] == 0 && direction[2] == 0) {
		actor.look_at = {}
		return true
	}
	actor.look_at = Look_At_State{
		active    = true,
		direction = direction,
		weight    = clamp(weight, 0, 1),
	}
	return true
}

// preview_actor_bone_names reports the skeleton's named joints for the player
// panel's clip/skeleton binding display (calls must hold the preview lock, or
// use the helper below which locks).
preview_actor_has_skeleton :: proc(handle: CoreEditor.Preview_Actor_Handle) -> bool {
	preview_state_lock()
	defer preview_state_unlock()
	actor := preview_actor_find_unlocked(handle)
	return actor != nil && len(actor.skeleton.rest) > 0
}

preview_actor_clip_name_at :: proc(
	handle: CoreEditor.Preview_Actor_Handle,
	index: int,
	allocator := context.temp_allocator,
) -> string {
	preview_state_lock()
	defer preview_state_unlock()
	actor := preview_actor_find_unlocked(handle)
	if actor == nil || index < 0 || index >= len(actor.clips) do return ""
	return strings.clone(actor.clips[index].name, allocator)
}

preview_actor_clip_count :: proc(handle: CoreEditor.Preview_Actor_Handle) -> int {
	preview_state_lock()
	defer preview_state_unlock()
	actor := preview_actor_find_unlocked(handle)
	if actor == nil do return 0
	return len(actor.clips)
}

// --- service provider -------------------------------------------------------

@(private)
preview_actor_service_create :: proc(
	instance: rawptr,
	desc: ^CoreEditor.Preview_Actor_Desc,
) -> CoreEditor.Preview_Actor_Handle {
	_ = instance
	s := &BF_GPU_STATE.module
	if !s.initialized || s.world == nil || desc == nil || len(desc.model_source) == 0 {
		return CoreEditor.PREVIEW_ACTOR_HANDLE_INVALID
	}
	preview_state_lock()
	defer preview_state_unlock()

	a := PREVIEW_STATE.allocator
	actor := new(Preview_Actor, a)
	if actor == nil do return CoreEditor.PREVIEW_ACTOR_HANDLE_INVALID

	entity := ECS.entity_create(&s.world.entities)
	if entity == ECS.ENTITY_INVALID {
		free(actor, a)
		return CoreEditor.PREVIEW_ACTOR_HANDLE_INVALID
	}

	PREVIEW_STATE.next_actor += 1
	actor.allocator = a
	actor.handle = CoreEditor.Preview_Actor_Handle(PREVIEW_STATE.next_actor)
	actor.alive = true
	actor.entity = entity
	actor.entity_handle = handle_from_entity(entity)
	actor.model_source = strings.clone(desc.model_source, a)
	actor.skeleton_source = strings.clone(desc.skeleton_source, a)
	actor.transform = desc.transform
	actor.visible = desc.visible

	preview_actor_parse_all(actor)
	append(&PREVIEW_STATE.actors, actor)
	// Register with the shared animation service entity space.
	gpu_skin_reserve_entity(&s.gpu, u32(entity.ix))
	return actor.handle
}

@(private)
preview_actor_service_update :: proc(
	instance: rawptr,
	handle: CoreEditor.Preview_Actor_Handle,
	desc: ^CoreEditor.Preview_Actor_Desc,
) -> bool {
	_ = instance
	if desc == nil do return false
	preview_state_lock()
	defer preview_state_unlock()
	actor := preview_actor_find_unlocked(handle)
	if actor == nil do return false

	source_changed :=
		actor.model_source != desc.model_source ||
		actor.skeleton_source != desc.skeleton_source
	actor.transform = desc.transform
	actor.visible = desc.visible
	if source_changed {
		a := actor.allocator
		delete(actor.model_source, a)
		delete(actor.skeleton_source, a)
		actor.model_source = strings.clone(desc.model_source, a)
		actor.skeleton_source = strings.clone(desc.skeleton_source, a)
		preview_actor_parse_all(actor)
	}
	return true
}

@(private)
preview_actor_service_destroy :: proc(
	instance: rawptr,
	handle: CoreEditor.Preview_Actor_Handle,
) {
	_ = instance
	if handle == CoreEditor.PREVIEW_ACTOR_HANDLE_INVALID do return
	preview_state_lock()
	defer preview_state_unlock()
	for i := 0; i < len(PREVIEW_STATE.actors); i += 1 {
		actor := PREVIEW_STATE.actors[i]
		if actor == nil || actor.handle != handle do continue
		ordered_remove(&PREVIEW_STATE.actors, i)
		actor.alive = false
		s := &BF_GPU_STATE.module
		if s.world != nil && actor.entity != ECS.ENTITY_INVALID {
			target := actor.entity
			_ = ECS.world_destroy_entity(s.world, &target)
		}
		// The render thread may still reference the palette/mesh buffers from a
		// submitted frame; retire GPU resources until the next frame boundary.
		if actor.vertex_buffer.buffer != {} || actor.index_buffer.buffer != {} ||
		   actor.palette_buffer.buffer != {} {
			append(&PREVIEW_STATE.retired_gpu, actor)
		} else {
			preview_actor_free_assets(actor)
			delete(actor.model_source, actor.allocator)
			delete(actor.skeleton_source, actor.allocator)
			free(actor, actor.allocator)
		}
		return
	}
}

@(private)
preview_actor_service_entity :: proc(
	instance: rawptr,
	handle: CoreEditor.Preview_Actor_Handle,
) -> Core.Entity_Handle {
	_ = instance
	preview_state_lock()
	defer preview_state_unlock()
	actor := preview_actor_find_unlocked(handle)
	if actor == nil do return Core.ENTITY_HANDLE_INVALID
	return actor.entity_handle
}

@(private)
preview_actor_service_bounds :: proc(
	instance: rawptr,
	handle: CoreEditor.Preview_Actor_Handle,
	out_min: ^[3]f32,
	out_max: ^[3]f32,
) -> bool {
	_ = instance
	preview_state_lock()
	defer preview_state_unlock()
	actor := preview_actor_find_unlocked(handle)
	if actor == nil || !actor.has_bounds do return false
	world := preview_transform_matrix(actor)
	lo := [3]f32{1e30, 1e30, 1e30}
	hi := [3]f32{-1e30, -1e30, -1e30}
	for corner in 0 ..< 8 {
		p := [3]f32 {
			(corner & 1) != 0 ? actor.bounds_max[0] : actor.bounds_min[0],
			(corner & 2) != 0 ? actor.bounds_max[1] : actor.bounds_min[1],
			(corner & 4) != 0 ? actor.bounds_max[2] : actor.bounds_min[2],
		}
		w := mth.mat4_transform_point(world, p)
		preview_bounds_expand(&lo, &hi, {w[0], w[1], w[2]})
	}
	if out_min != nil do out_min^ = lo
	if out_max != nil do out_max^ = hi
	return true
}

@(private)
preview_actor_service_destroy_abi :: proc(instance: rawptr) {
	if instance == nil do return
	// Tear down any actors still alive when the service is unregistered.
	preview_state_lock()
	for i := len(PREVIEW_STATE.actors) - 1; i >= 0; i -= 1 {
		actor := PREVIEW_STATE.actors[i]
		if actor == nil do continue
		actor.alive = false
		if BF_GPU_STATE.vulkan.device != nil do preview_actor_destroy_gpu(actor)
		preview_actor_free_assets(actor)
		delete(actor.model_source, actor.allocator)
		delete(actor.skeleton_source, actor.allocator)
		free(actor, actor.allocator)
	}
	clear(&PREVIEW_STATE.actors)
	preview_state_unlock()
	free(cast(^CoreEditor.Preview_Actor_Service_ABI)instance, context.allocator)
}

@(private)
new_preview_actor_service :: proc(allocator := context.allocator) -> ^CoreEditor.Preview_Actor_Service_ABI {
	svc := new(CoreEditor.Preview_Actor_Service_ABI, allocator)
	if svc == nil do return nil
	svc.instance = cast(rawptr)svc
	svc.destroy = preview_actor_service_destroy_abi
	svc.create = preview_actor_service_create
	svc.update = preview_actor_service_update
	svc.destroy_actor = preview_actor_service_destroy
	svc.entity = preview_actor_service_entity
	svc.bounds = preview_actor_service_bounds
	return svc
}
