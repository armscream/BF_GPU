// BF_GPU/Draw_Group.odin
//
// Host-side mirror of the per-(mesh, material, LOD, raster, pipeline, domain)
// partition the GPU culling chain produces. Instances sharing every dimension
// of the draw key collapse into one indirect draw command. Rebuilt every frame
// from Render_Scene; never owns GPU resource ids.

package BF_GPU

import "base:runtime"
import "core:log"

// Draw_Group_Key is the compact identifier for one indirect draw command.
// Equality is structural; the layout packs into two u64 halves.
Draw_Group_Key :: struct {
	domain:         Render_Domain,
	pipeline:       Render_Pipeline,
	material_class: Render_Material_Class,
	cull_mode:      Render_Cull_Mode,
	lod:            u16,
	_padding:       u16,
	material:       GPU_Material_ID,
	mesh:           GPU_Mesh_ID,
}

// draw_group_key_equal is the structural comparator (used by the map and tests).
draw_group_key_equal :: proc(a, b: Draw_Group_Key) -> bool {
	return a.domain == b.domain &&
	       a.pipeline == b.pipeline &&
	       a.material_class == b.material_class &&
	       a.cull_mode == b.cull_mode &&
	       a.lod == b.lod &&
	       a.material == b.material &&
	       a.mesh == b.mesh
}

// FNV-1a over the key's four u32 words.
draw_group_key_hash :: proc(k: Draw_Group_Key) -> u64 {
	bits: [4]u32 = {
		u32(k.domain) | (u32(k.pipeline) << 8) | (u32(k.material_class) << 16) | (u32(k.cull_mode) << 24),
		u32(k.lod),
		u32(k.material),
		u32(k.mesh),
	}
	h: u64 = 0xcbf29ce484222325
	for b in bits {
		h ~= u64(b)
		h *= 0x100000001b3
	}
	return h
}

// ---------------------------------------------------------------------------
// Draw group.
// ---------------------------------------------------------------------------

// Draw_Group is one indirect draw command's worth of state. The instance slots
// live in the set's flat `instances` array at [instance_offset, +instance_count)
// so the per-frame partition owns a single contiguous list instead of one
// allocation per group.
Draw_Group :: struct {
	key:             Draw_Group_Key,
	instance_count:  u32,
	instance_offset: u32,
	// Stable index into Draw_Group_Set.groups for the current frame.
	group_index:     u32,
}

// Sentinel used by the two-pass build for slots that do not join a group.
DRAW_GROUP_INVALID :: ~u32(0)

// ---------------------------------------------------------------------------
// Draw group set.
// ---------------------------------------------------------------------------

// Draw_Group_Set is the per-frame partition. `groups` is the canonical order
// draw commands emit in; `by_key` merges instances sharing a key in O(1).
// `instances` is the flat, per-group contiguous slot list (SoA) and the two
// scratch arrays are reused across builds so a rebuild is allocation-free.
Draw_Group_Set :: struct {
	allocator:      runtime.Allocator,
	groups:         [dynamic]Draw_Group,
	by_key:         map[u64]u32,
	instances:      [dynamic]u32,
	// slot_groups maps a Render_Scene slot to its group during the build; the
	// cursors give the scatter pass one write position per group.
	slot_groups:    [dynamic]u32,
	group_cursors:  [dynamic]u32,
	// Per-command table consumed by the GPU compaction pass. One row per
	// loader-built candidate command slot.
	table:          [dynamic]Gpu_Draw_Group,
}

DRAW_GROUP_SET_DEFAULT_CAPACITY :: 64

draw_group_set_init :: proc(set: ^Draw_Group_Set, allocator := context.allocator) {
	if set == nil do return
	set.allocator = allocator
	set.groups = make([dynamic]Draw_Group, 0, DRAW_GROUP_SET_DEFAULT_CAPACITY, allocator)
	set.by_key = make(map[u64]u32, allocator)
	set.instances = make([dynamic]u32, 0, DRAW_GROUP_SET_DEFAULT_CAPACITY * 16, allocator)
	set.slot_groups = make([dynamic]u32, 0, DRAW_GROUP_SET_DEFAULT_CAPACITY * 16, allocator)
	set.group_cursors = make([dynamic]u32, 0, DRAW_GROUP_SET_DEFAULT_CAPACITY, allocator)
	set.table = make([dynamic]Gpu_Draw_Group, 0, DRAW_GROUP_SET_DEFAULT_CAPACITY, allocator)
}

draw_group_set_destroy :: proc(set: ^Draw_Group_Set) {
	if set == nil || set.allocator.procedure == nil do return
	delete(set.groups)
	delete(set.by_key)
	delete(set.instances)
	delete(set.slot_groups)
	delete(set.group_cursors)
	delete(set.table)
	set^ = {}
}

draw_group_set_is_valid :: #force_inline proc(set: ^Draw_Group_Set) -> bool {
	return set != nil && set.allocator.procedure != nil
}

// draw_group_set_clear empties the set without releasing allocations.
draw_group_set_clear :: proc(set: ^Draw_Group_Set) {
	if !draw_group_set_is_valid(set) do return
	clear(&set.groups)
	clear(&set.by_key)
	clear(&set.instances)
	clear(&set.table)
}

// ---------------------------------------------------------------------------
// Key derivation.
// ---------------------------------------------------------------------------

// draw_group_key_compute derives the draw key for one Render_Instance.
// Returns false when the instance cannot draw this frame (unresolved model,
// pending asset). The host keys on the model's first mesh; the GPU culling
// shader splits per-mesh draws itself.
draw_group_key_compute :: proc(
	store: ^GPU_Resource_Store,
	gpu: ^GPU_Scene,
	instance: ^Render_Instance,
) -> (
	key: Draw_Group_Key,
	ok: bool,
) {
	if !gpu_store_is_valid(store) do return {}, false
	if .Pending_Asset in instance.flags do return {}, false
	if instance.gpu_model == GPU_MODEL_INVALID do return {}, false

	model := gpu_model_get(store, instance.gpu_model)
	if model == nil || model.meshes_count == 0 do return {}, false

	mesh_index := model.meshes_offset
	if int(mesh_index) >= len(store.meshes) do return {}, false

	material_id := gpu_instance_material(store, instance)
	if material_id == GPU_MATERIAL_INVALID do return {}, false
	material := gpu_material_get(store, material_id)
	if material == nil do return {}, false

	key = Draw_Group_Key {
		domain         = .Geometry,
		pipeline       = gpu.settings.mesh_shaders ? .Mesh : .Traditional,
		material_class = material.flags & MATERIAL_FLAG_TRANSPARENT != 0 ? .Transparent : .Opaque,
		cull_mode      = material.flags & MATERIAL_FLAG_DOUBLE_SIDED != 0 ? .None : .Back,
		lod            = int(instance.spatial_index) < len(gpu.culling) ? gpu.culling[instance.spatial_index].lod : 0,
		material       = material_id,
		mesh           = GPU_Mesh_ID(mesh_index),
	}
	return key, true
}

// ---------------------------------------------------------------------------
// Set build.
// ---------------------------------------------------------------------------

// draw_group_set_build rebuilds the per-frame partition. Every live,
// non-pending instance contributes to exactly one group; instances sharing a
// key merge. Groups keep stable insertion order so the indirect command
// layout stays deterministic.
draw_group_set_build :: proc(
	set: ^Draw_Group_Set,
	gpu: ^GPU_Scene,
	scene: ^Render_Scene,
	store: ^GPU_Resource_Store,
) {
	if !draw_group_set_is_valid(set) do return
	if !render_scene_is_valid(scene) || !gpu_store_is_valid(store) do return

	draw_group_set_clear(set)

	if len(scene.instances) == 0 do return

	// Pass 1: assign each contributing slot a group and count it. Group
	// insertion order follows first occurrence, keeping emission deterministic.
	slot_groups := &set.slot_groups
	resize(slot_groups, len(scene.instances))
	for &gi in slot_groups do gi = DRAW_GROUP_INVALID

	for slot in 0 ..< len(scene.instances) {
		instance := &scene.instances[slot]
		if .Live not_in instance.flags do continue
		key, ok := draw_group_key_compute(store, gpu, instance)
		if !ok do continue

		hash := draw_group_key_hash(key)
		group_index: u32
		if existing, found := set.by_key[hash]; found && draw_group_key_equal(set.groups[existing].key, key) {
			group_index = existing
		} else {
			// Re-check equality: a hash collision could pair distinct keys.
			group_index = u32(len(set.groups))
			append(&set.groups, Draw_Group {
				key         = key,
				group_index = group_index,
			})
			set.by_key[hash] = group_index
		}
		set.groups[group_index].instance_count += 1
		slot_groups[slot] = group_index
	}

	// Prefix-sum the group sizes into instance offsets, then scatter the slots
	// into one flat array; within-group order follows ascending scene slot.
	total: u32 = 0
	for &g in set.groups {
		g.instance_offset = total
		total += g.instance_count
	}
	resize(&set.instances, int(total))

	cursors := &set.group_cursors
	resize(cursors, len(set.groups))
	for &g in set.groups do cursors[g.group_index] = g.instance_offset
	for slot in 0 ..< len(scene.instances) {
		gi := slot_groups[slot]
		if gi == DRAW_GROUP_INVALID do continue
		pos := cursors[gi]
		set.instances[pos] = u32(slot)
		cursors[gi] = pos + 1
	}
}

// draw_group_set_build_table snapshots the loader-built candidate command
// slots into the GPU-facing table. One row per candidate command (not per
// instance-key group): the GPU chain owns the per-model instance ranges, so
// models sharing a draw key still write their own command slots.
draw_group_set_build_table :: proc(set: ^Draw_Group_Set, gpu: ^GPU_Scene) {
	if !draw_group_set_is_valid(set) || gpu == nil do return
	clear(&set.table)

	for &alloc in gpu.mesh_allocations.data {
		for pipeline in 0 ..< PIPELINE_COUNT {
			if alloc.active_types[pipeline][0] == 0 do continue
			command_index := alloc.indirect_indices[pipeline][0]
			if pipeline == PIPELINE_TRADITIONAL && int(command_index) >= len(gpu.indirect_commands) do continue

			capacity := u32(ASSET_INSTANCE_CAPACITY)
			if pipeline == PIPELINE_MESHLET {
				if int(alloc.descriptor_index) < len(gpu.meshlet_draw_descriptors) {
					capacity = gpu.meshlet_draw_descriptors[alloc.descriptor_index].max_instances
				}
			} else if int(alloc.descriptor_index) < len(gpu.draw_descriptors.data) {
				capacity = gpu.draw_descriptors.data[alloc.descriptor_index].max_instances
			}
			append(&set.table, Gpu_Draw_Group {
				command_index     = command_index,
				instance_offset   = alloc.instance_offsets[pipeline][0],
				instance_capacity = capacity,
				descriptor_index  = alloc.descriptor_index,
				material_class    = alloc.material_class,
				pipeline          = u32(pipeline),
			})
		}
	}
}

// Sum of the instance ranges the table reserves (upper bound on visible
// instances the culling chain can publish).
draw_group_table_instance_capacity :: proc(set: ^Draw_Group_Set) -> u32 {
	if !draw_group_set_is_valid(set) do return 0
	total: u32 = 0
	for &row in set.table do total += row.instance_capacity
	return total
}

// ---------------------------------------------------------------------------
// Query helpers.
// ---------------------------------------------------------------------------

// draw_group_indirect_count returns the number of groups matching
// (domain, pipeline) -- the value pushed into the per-domain region of
// .Global_Draw_Count.
draw_group_indirect_count :: proc(
	set: ^Draw_Group_Set,
	domain: Render_Domain,
	pipeline: Render_Pipeline,
) -> u32 {
	if !draw_group_set_is_valid(set) do return 0
	count: u32 = 0
	for &g in set.groups {
		if g.key.domain == domain && g.key.pipeline == pipeline {
			count += 1
		}
	}
	return count
}

// draw_group_emit_commands appends one GPU_Indirect_Command per matching
// group in stable insertion order. `first_index` / `vertex_offset` are zero
// today (single geometry arena) but threaded through for per-mesh offsets.
draw_group_emit_commands :: proc(
	set: ^Draw_Group_Set,
	domain: Render_Domain,
	pipeline: Render_Pipeline,
	out: ^[dynamic]GPU_Indirect_Command,
) {
	if !draw_group_set_is_valid(set) || out == nil do return
	for &g in set.groups {
		if g.key.domain != domain || g.key.pipeline != pipeline do continue
		append(
			out,
			GPU_Indirect_Command {
				index_count    = 0,
				instance_count = g.instance_count,
				first_index    = 0,
				vertex_offset  = 0,
				first_instance = 0,
			},
		)
	}
}

// Total number of groups in the set, regardless of domain or pipeline.
draw_group_set_total_count :: #force_inline proc(set: ^Draw_Group_Set) -> u32 {
	if !draw_group_set_is_valid(set) do return 0
	return u32(len(set.groups))
}

// Host-side resident bytes of the set (group slots + instance slots).
draw_group_set_byte_count :: proc(set: ^Draw_Group_Set) -> uint {
	if !draw_group_set_is_valid(set) do return 0
	bytes: uint = uint(len(set.groups)) * uint(size_of(Draw_Group))
	bytes += uint(len(set.instances)) * uint(size_of(u32))
	bytes += uint(len(set.by_key)) * (uint(size_of(u64)) + uint(size_of(u32)))
	bytes += uint(len(set.table)) * uint(size_of(Gpu_Draw_Group))
	return bytes
}

// One-line debug summary of the partition.
draw_group_set_log_summary :: proc(set: ^Draw_Group_Set) {
	if !draw_group_set_is_valid(set) do return
	total := draw_group_set_total_count(set)
	tr := draw_group_indirect_count(set, .Geometry, .Traditional)
	ml := draw_group_indirect_count(set, .Geometry, .Mesh)
	log.debugf(
		"[BF_GPU/Draw_Group] groups=%d traditional=%d meshlet=%d",
		total,
		tr,
		ml,
	)
}
