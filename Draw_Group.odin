// BF_GPU/Draw_Group.odin
// Host-side mirror of the per-(mesh, material, LOD, raster, pipeline, domain)
// draw partition. Rebuilt every frame from Render_Scene; never owns GPU ids.

package BF_GPU

import "base:runtime"
import "core:log"
import "core:slice"

// Compact structural key for one indirect draw command.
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

// One indirect draw command's state; instance slots live in the set's flat
// `instances` slice at [instance_offset, +instance_count).
Draw_Group :: struct {
	key:             Draw_Group_Key,
	instance_count:  u32,
	instance_offset: u32,
	group_index:     u32,
}

// Sentinel for slots that do not join a group.
DRAW_GROUP_INVALID :: ~u32(0)

// Per-frame partition. `groups` is canonical emission order; `by_key` merges
// instances sharing a key. Scratch arrays are reused so rebuild is allocation-free.
Draw_Group_Set :: struct {
	allocator:      runtime.Allocator,
	groups:         [dynamic]Draw_Group,
	by_key:         map[u64]u32,
	instances:      [dynamic]u32,
	// slot_groups maps a Render_Scene slot to its group during the build;
	// group_cursors are the scatter write positions.
	slot_groups:    [dynamic]u32,
	group_cursors:  [dynamic]u32,
	// Per-command table consumed by the GPU compaction pass, one row per
	// loader-built candidate command slot.
	table:          [dynamic]Gpu_Draw_Group,
	// Distinct (pipeline, material_class) runs in `table`.
	batch_count:    u32,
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

// Empties the set without releasing allocations.
draw_group_set_clear :: proc(set: ^Draw_Group_Set) {
	if !draw_group_set_is_valid(set) do return
	clear(&set.groups)
	clear(&set.by_key)
	clear(&set.instances)
	clear(&set.table)
	set.batch_count = 0
}

// Derives the key for one Render_Instance; false when it cannot draw this frame
// (unresolved model, pending asset). Keys on the model's first mesh; the culling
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

	material_class, cull_mode := material_render_attributes(material.flags)
	key = Draw_Group_Key {
		domain         = .Geometry,
		pipeline       = gpu.settings.mesh_shaders ? .Mesh : .Traditional,
		material_class = material_class,
		cull_mode      = cull_mode,
		lod            = int(instance.spatial_index) < len(gpu.culling) ? gpu.culling[instance.spatial_index].lod : 0,
		material       = material_id,
		mesh           = GPU_Mesh_ID(mesh_index),
	}
	return key, true
}

// Rebuilds the partition: every live instance joins one group, instances sharing
// a key merge, and group insertion order stays deterministic.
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

	// Pass 1: assign each contributing slot a group and count it.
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
			// Hash collision: only reuse the found group when the keys match.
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

	// Prefix-sum group sizes into instance offsets, then scatter slots in
	// ascending scene-slot order.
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

// Snapshots the loader-built candidate command slots into `table`.
// One row per candidate command (not per instance): instances of the same
// mesh+material share one indirect command. Rows sort and dedupe by pipeline
// state, and evicted-model rows are dropped.
@(private = "file")
draw_group_row_batch_less :: proc(a, b: Gpu_Draw_Group) -> bool {
	if a.pipeline != b.pipeline do return a.pipeline < b.pipeline
	if a.material_class != b.material_class do return a.material_class < b.material_class
	if a.shadow_class != b.shadow_class do return a.shadow_class < b.shadow_class
	if a.command_index != b.command_index do return a.command_index < b.command_index
	if a.descriptor_index != b.descriptor_index do return a.descriptor_index < b.descriptor_index
	if a.lod_base != b.lod_base do return a.lod_base < b.lod_base
	return a.instance_offset < b.instance_offset
}

@(private = "file")
draw_group_row_identical :: proc(a, b: Gpu_Draw_Group) -> bool {
	return a.command_index == b.command_index &&
	       a.instance_offset == b.instance_offset &&
	       a.instance_capacity == b.instance_capacity &&
	       a.descriptor_index == b.descriptor_index &&
	       a.material_class == b.material_class &&
	       a.pipeline == b.pipeline &&
	       a.shadow_class == b.shadow_class &&
	       a.lod_base == b.lod_base
}

// Sorts by pipeline state and folds identical duplicate rows in place.
@(private = "file")
draw_group_table_batch :: proc(table: ^[dynamic]Gpu_Draw_Group) {
	if len(table^) < 2 do return
	slice.sort_by(table^[:], draw_group_row_batch_less)

	write := 1
	for read in 1 ..< len(table^) {
		if draw_group_row_identical(table^[write - 1], table^[read]) do continue
		table^[write] = table^[read]
		write += 1
	}
	resize(table, write)
}

// Number of contiguous (pipeline, material_class) runs in a sorted table.
@(private = "file")
draw_group_table_batch_count :: proc(table: []Gpu_Draw_Group) -> u32 {
	if len(table) == 0 do return 0
	count: u32 = 1
	for i in 1 ..< len(table) {
		if table[i].pipeline != table[i - 1].pipeline ||
		   table[i].material_class != table[i - 1].material_class {
			count += 1
		}
	}
	return count
}

draw_group_set_build_table :: proc(set: ^Draw_Group_Set, gpu: ^GPU_Scene) {
	if !draw_group_set_is_valid(set) || gpu == nil do return
	clear(&set.table)
	set.batch_count = 0

	// Skip evicted models (max_instances == 0) so their dead rows never reach
	// the reset / compaction dispatches.
	for &model_alloc in gpu.model_allocations.data {
		if model_alloc.max_instances == 0 do continue

		mesh_end := int(model_alloc.mesh_alloc_offset) + int(model_alloc.mesh_alloc_count)
		mesh_end = min(mesh_end, len(gpu.mesh_allocations.data))
		for mesh_index in int(model_alloc.mesh_alloc_offset) ..< mesh_end {
			mesh_alloc := &gpu.mesh_allocations.data[mesh_index]
			slot_offset := u32(mesh_index) - model_alloc.mesh_alloc_offset
			lod_base := model_alloc.mesh_alloc_offset + (slot_offset / ASSET_LOD_SLOTS) * ASSET_LOD_SLOTS
			for pipeline in 0 ..< PIPELINE_COUNT {
				if mesh_alloc.active_types[pipeline][0] == 0 do continue
				command_index := mesh_alloc.indirect_indices[pipeline][0]
				if pipeline == PIPELINE_TRADITIONAL && int(command_index) >= len(gpu.indirect_commands) do continue

				capacity := u32(ASSET_INSTANCE_CAPACITY)
				if pipeline == PIPELINE_MESHLET {
					if int(mesh_alloc.descriptor_index) < len(gpu.meshlet_draw_descriptors) {
						capacity = gpu.meshlet_draw_descriptors[mesh_alloc.descriptor_index].max_instances
					}
				} else if int(mesh_alloc.descriptor_index) < len(gpu.draw_descriptors.data) {
					capacity = gpu.draw_descriptors.data[mesh_alloc.descriptor_index].max_instances
				}
				append(&set.table, Gpu_Draw_Group {
					command_index     = command_index,
					instance_offset   = mesh_alloc.instance_offsets[pipeline][0],
					instance_capacity = capacity,
					descriptor_index  = mesh_alloc.descriptor_index,
					material_class    = mesh_alloc.material_class,
					pipeline          = u32(pipeline),
					shadow_class      = mesh_alloc.shadow_class,
					lod_base          = lod_base,
				})
			}
		}
	}

	draw_group_table_batch(&set.table)
	set.batch_count = draw_group_table_batch_count(set.table[:])
}

// Number of pipeline-state batches the current table occupies.
draw_group_set_batch_count :: #force_inline proc(set: ^Draw_Group_Set) -> u32 {
	if !draw_group_set_is_valid(set) do return 0
	return set.batch_count
}

// Sum of the instance ranges the table reserves (upper bound on visible
// instances the culling chain can publish).
draw_group_table_instance_capacity :: proc(set: ^Draw_Group_Set) -> u32 {
	if !draw_group_set_is_valid(set) do return 0
	total: u32 = 0
	for &row in set.table do total += row.instance_capacity
	return total
}

// Number of groups matching (domain, pipeline).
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

// Appends one GPU_Indirect_Command per matching group in insertion order.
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

draw_group_set_total_count :: #force_inline proc(set: ^Draw_Group_Set) -> u32 {
	if !draw_group_set_is_valid(set) do return 0
	return u32(len(set.groups))
}

// Host-side resident bytes of the set.
draw_group_set_byte_count :: proc(set: ^Draw_Group_Set) -> uint {
	if !draw_group_set_is_valid(set) do return 0
	bytes: uint = uint(len(set.groups)) * uint(size_of(Draw_Group))
	bytes += uint(len(set.instances)) * uint(size_of(u32))
	bytes += uint(len(set.by_key)) * (uint(size_of(u64)) + uint(size_of(u32)))
	bytes += uint(len(set.table)) * uint(size_of(Gpu_Draw_Group))
	return bytes
}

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
