// GPU indirect-count rendering. DrawCompaction.comp walks the host-built draw
// group table and fills the compact command/descriptor/count lists, split into
// one region per Render_Material_Class. The vertex shader resolves its descriptor
// through compact_descriptor_index[gl_DrawID]. Counts and commands stay
// GPU-resident; only the compact count readback is a one-frame-old diagnostic.
// On CPU visibility or failed compaction, record keeps the sparse full-array draw.

package BF_GPU

import "core:log"
import "core:os"
import "core:strconv"
import "core:strings"

import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"

// Slots in the traditional region (VkDrawIndexedIndirectCommand) and the meshlet
// region (VkDrawMeshTasksIndirectCommandEXT) of .Global_Indirect_Command.
TR_TRADITIONAL_BUCKET_COUNT :: u32(4)
ML_MESHLET_BUCKET_COUNT      :: u32(4)

// Sentinel for "draw every material class" (shadow / overdraw). Material
// classes are 0..4 (opaque static/skinned + transparent); shadow caster
// classes start at COMPACT_CLASS_SHADOW_STATIC.
TR_DRAW_CLASS_ALL :: u32(0xFFFFFFFF)
MATERIAL_COMPACT_CLASS_COUNT :: u32(5)
// Opaque classes sorted front-to-back (back/none, static then skinned).
SORTED_COMPACT_CLASS_COUNT :: u32(4)

// Commands each material-class region can hold. Must match the shader's
// push-constant compactClassCapacity.
compact_draw_class_capacity :: #force_inline proc(total_capacity: u64) -> u64 {
	return total_capacity / u64(COMPACT_DRAW_CLASS_COUNT)
}

// Element offset of a class's region; out-of-range classes clamp to the last region.
compact_draw_class_region :: #force_inline proc(total_capacity: u64, material_class: u32) -> u64 {
	class := min(material_class, COMPACT_DRAW_CLASS_COUNT - 1)
	return u64(class) * compact_draw_class_capacity(total_capacity)
}

// Base the vertex shader adds to gl_DrawID (which restarts at zero per class indirect draw).
compact_descriptor_class_base :: #force_inline proc(total_capacity: u64, material_class: u32) -> u32 {
	return u32(compact_draw_class_region(total_capacity, material_class))
}

@(private = "file")
TR_STRIDE_BYTES :: u32(size_of(GPU_Indirect_Command))

@(private = "file")
ML_STRIDE_BYTES :: u32(ML_INDIRECT_CMD_STRIDE_BYTES)

// Snapshots the per-region stride + max-count values for one draw domain.
Indirect_Count_Bucket :: struct {
	stride_bytes:   u32, // bytes per indirect command entry
	bucket_count:   u32, // number of slots the region holds
	region_offset:  u32, // byte offset into .Global_Indirect_Command
}

// The meshlet region follows the four traditional entries (4 * 20 bytes).
indirect_count_buckets_meshlet :: proc() -> Indirect_Count_Bucket {
	return Indirect_Count_Bucket {
		stride_bytes  = ML_STRIDE_BYTES,
		bucket_count  = ML_MESHLET_BUCKET_COUNT,
		region_offset = TR_TRADITIONAL_BUCKET_COUNT * TR_STRIDE_BYTES,
	}
}

// Upper-bound maxDrawCount pushed into .Global_Draw_Count; the draw reads the
// lower GPU-resident count from countBuffer.
indirect_count_value_for :: proc(bucket: Indirect_Count_Bucket) -> u32 {
	return bucket.bucket_count
}

// Counts non-empty buckets (host-side estimate for .Global_Draw_Count).
indirect_count_compacted_count :: proc(
	bucket_counts: []u32,
	bucket_count: u32,
) -> u32 {
	count: u32 = 0
	max_count := min(u32(len(bucket_counts)), bucket_count)
	for i in u32(0) ..< max_count {
		if bucket_counts[i] > 0 do count += 1
	}
	return count
}

// Counts non-empty buckets in the traditional region (indices 0..3), capped.
indirect_count_compacted_count_traditional :: proc(bucket_counts: []u32) -> u32 {
	view := bucket_counts
	if u32(len(view)) > TR_TRADITIONAL_BUCKET_COUNT {
		view = view[:TR_TRADITIONAL_BUCKET_COUNT]
	}
	return indirect_count_compacted_count(view, TR_TRADITIONAL_BUCKET_COUNT)
}

// Counts non-empty buckets in the meshlet region (indices 4..7).
indirect_count_compacted_count_meshlet :: proc(bucket_counts: []u32) -> u32 {
	all := bucket_counts
	if u32(len(all)) >= GEOMETRY_BUCKET_COUNT {
		view := all[ML_BUCKET_MESHLET_FIRST:][:ML_MESHLET_BUCKET_COUNT]
		return indirect_count_compacted_count(view, ML_MESHLET_BUCKET_COUNT)
	}
	return 0
}

// True when per-layer shadow compaction can supply the shadow draw lists.
indirect_count_shadow_compaction_active :: proc(frame: ^Frame_Context_State) -> bool {
	if !indirect_count_compaction_active(frame) do return false
	if !shadow_compaction_enabled() do return false
	if VULKAN_COMPACTION_STATE.shadow_pipeline == nil do return false
	if VULKAN_SHADOW_STATE.pipeline_solid_static == nil do return false
	if VULKAN_SHADOW_STATE.pipeline_solid_static_back == nil do return false
	if frame.buffers[Gpu_Buffer_Kind.Global_Shadow_Compact_Indirect_Command].handle == 0 do return false
	if frame.buffers[Gpu_Buffer_Kind.Global_Shadow_Compact_Draw_Count].handle == 0 do return false
	return true
}

// Issues vkCmdDrawIndexedIndirectCount for one (layer, region) shadow compact
// list. The vertex shader reads the descriptor from the shared descriptor
// buffer at the shadow region base pushed here.
indirect_count_record_shadow_region :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	layer: u32,
	region: u32,
	push_layout: vk.PipelineLayout = {},
	push_pc: ^PC_Traditional_Meshlet_Pass = nil,
) -> bool {
	if cmd_buffer == {} || frame == nil do return false
	if !indirect_count_shadow_compaction_active(frame) do return false
	cmd_handle := frame.buffers[Gpu_Buffer_Kind.Global_Shadow_Compact_Indirect_Command].handle
	cmd_entry, cmd_ok := VULKAN_BUFFER_MAP[cmd_handle]
	count_handle := frame.buffers[Gpu_Buffer_Kind.Global_Shadow_Compact_Draw_Count].handle
	count_entry, count_ok := VULKAN_BUFFER_MAP[count_handle]
	if !cmd_ok || !count_ok || cmd_entry == nil || count_entry == nil do return false
	if cmd_entry.buffer == {} || count_entry.buffer == {} do return false

	max_draws := u32(min(u64(BF_GPU_STATE.module.gpu.frame_draw_group_count), u64(SHADOW_COMPACT_CLASS_CAPACITY)))
	if max_draws == 0 do return true
	class := layer * SHADOW_REGION_COUNT + min(region, SHADOW_REGION_COUNT - 1)
	if class >= SHADOW_COMPACT_CLASS_COUNT do return false

	if push_layout != {} && push_pc != nil {
		pc_class := push_pc^
		pc_class.base_descriptor_offset = SHADOW_COMPACT_DESCRIPTOR_BASE + class * SHADOW_COMPACT_CLASS_CAPACITY
		vk.CmdPushConstants(
			cmd_buffer,
			push_layout,
			{.VERTEX, .FRAGMENT},
			0,
			TR_PC_BYTE_SIZE,
			cast([^]u8)&pc_class,
		)
	}

	vk.CmdDrawIndexedIndirectCount(
		cmd_buffer,
		cmd_entry.buffer,
		vk.DeviceSize(u64(class) * u64(SHADOW_COMPACT_CLASS_CAPACITY) * u64(TR_STRIDE_BYTES)),
		count_entry.buffer,
		vk.DeviceSize(u64(class) * 4),
		max_draws,
		TR_STRIDE_BYTES,
	)
	return true
}

// Issues vkCmdDrawIndexedIndirectCount over the compacted list, or the sparse
// full-array draw when compaction is unavailable.
indirect_count_record_compact_region :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	material_class: u32,
	push_layout: vk.PipelineLayout = {},
	push_pc: ^PC_Traditional_Meshlet_Pass = nil,
) -> bool {
	if cmd_buffer == {} || frame == nil do return false
	if !indirect_count_compaction_active(frame) do return false

	compact_handle := frame.buffers[Gpu_Buffer_Kind.Global_Compact_Indirect_Command].handle
	compact_entry, compact_ok := VULKAN_BUFFER_MAP[compact_handle]
	if !compact_ok || compact_entry == nil || compact_entry.buffer == {} do return false
	count_handle := frame.buffers[Gpu_Buffer_Kind.Global_Compact_Draw_Count].handle
	count_entry, count_ok := VULKAN_BUFFER_MAP[count_handle]
	if !count_ok || count_entry == nil || count_entry.buffer == {} do return false

	compact_capacity := frame.buffers[Gpu_Buffer_Kind.Global_Compact_Indirect_Command].capacity
	class_capacity := compact_draw_class_capacity(compact_capacity)
	max_draws := u32(BF_GPU_STATE.module.gpu.frame_draw_group_count)
	max_draws = u32(min(u64(max_draws), class_capacity))
	if max_draws == 0 do return true
	class := min(material_class, COMPACT_DRAW_CLASS_COUNT - 1)

	if push_layout != {} && push_pc != nil {
		pc_class := push_pc^
		pc_class.base_descriptor_offset = compact_descriptor_class_base(compact_capacity, class)
		vk.CmdPushConstants(
			cmd_buffer,
			push_layout,
			{.VERTEX, .FRAGMENT},
			0,
			TR_PC_BYTE_SIZE,
			cast([^]u8)&pc_class,
		)
	}

	vk.CmdDrawIndexedIndirectCount(
		cmd_buffer,
		compact_entry.buffer,
		vk.DeviceSize(compact_draw_class_region(compact_capacity, class) * u64(TR_STRIDE_BYTES)),
		count_entry.buffer,
		vk.DeviceSize(u64(class) * 4),
		max_draws,
		TR_STRIDE_BYTES,
	)
	return true
}

indirect_count_record_traditional :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	material_class: u32,
	// Caller's push-constant block, republished per class so the vertex shader can
	// add the class region base to gl_DrawID.
	push_layout: vk.PipelineLayout = {},
	push_pc: ^PC_Traditional_Meshlet_Pass = nil,
) -> bool {
	if cmd_buffer == {} || frame == nil do return false
	if !vulkan_traditional_initialized() do return true

	if indirect_count_compaction_active(frame) {
		// Overdraw passes need every material class; shadow regions are drawn
		// explicitly by the shadow pass, never through TR_DRAW_CLASS_ALL.
		if material_class == TR_DRAW_CLASS_ALL {
			ok := true
			for class in u32(0) ..< MATERIAL_COMPACT_CLASS_COUNT {
				ok = indirect_count_record_compact_region(cmd_buffer, frame, class, push_layout, push_pc) && ok
			}
			return ok
		}
		return indirect_count_record_compact_region(cmd_buffer, frame, material_class, push_layout, push_pc)
	}

	// Sparse fallback: draw the whole resident command array; the fragment shader
	// discards the other class.
	indirect_handle := frame.buffers[Gpu_Buffer_Kind.Global_Indirect_Command].handle
	indirect_entry, indirect_ok := VULKAN_BUFFER_MAP[indirect_handle]
	if !indirect_ok || indirect_entry == nil || indirect_entry.buffer == {} {
		return true // no geometry; the reset + culling chain still ran upstream
	}

	// Every (mesh, lod) owns its command slot, so non-empty slots are sparse.
	// Drawing the whole array costs a few dozen no-op commands and is correct
	// regardless of LOD; truncating to a GPU count would drop later slots.
	draw_count := u32(len(BF_GPU_STATE.module.gpu.indirect_commands))
	if draw_count == 0 do return true
	if draw_count > 1024 do draw_count = 1024
	// Sparse fallback callers (shadow / overdraw) have no compact class push,
	// so publish the caller's block before the draw; without it the vertex
	// shader reads a null frame context.
	if push_layout != {} && push_pc != nil {
		vk.CmdPushConstants(
			cmd_buffer,
			push_layout,
			{.VERTEX, .FRAGMENT},
			0,
			TR_PC_BYTE_SIZE,
			cast([^]u8)push_pc,
		)
	}
	vk.CmdDrawIndexedIndirect(
		cmd_buffer,
		indirect_entry.buffer,
		0, // offset into .Global_Indirect_Command
		draw_count,
		TR_STRIDE_BYTES,
	)
	return true
}

// Issues one vkCmdDrawMeshTasksIndirectEXT over the dense meshlet list. Zero
// groupCountX commands are GPU no-ops. No-op when meshlet state is uninitialised.
indirect_count_record_meshlet :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame: ^Frame_Context_State,
) -> bool {
	if cmd_buffer == {} || frame == nil do return false
	if !vulkan_meshlet_initialized() do return true

	draw_count := frame.frame_ctx.global_meshlet_commands_count
	if draw_count == 0 do return true

	entry, ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Global_Meshlet_Indirect_Command].handle]
	if !ok || entry == nil || entry.buffer == {} do return true

	vk.CmdDrawMeshTasksIndirectEXT(
		cmd_buffer,
		entry.buffer,
		0,
		draw_count,
		ML_INDIRECT_CMD_STRIDE_BYTES,
	)
	return true
}

// DrawCompaction.comp walks the host-built draw group table in stable order.
COMPACTION_SHADER_PATH :: "Passes/Compaction/DrawCompaction.comp"
// Reorders the opaque compact regions front-to-back after compaction.
SORT_COMPACT_SHADER_PATH :: "Passes/Compaction/SortCompactDraws.comp"
// Per-layer shadow caster culling and LOD compaction.
SHADOW_COMPACTION_SHADER_PATH :: "Passes/Compaction/ShadowCompaction.comp"
// Fallback workgroup size; the actual value comes from the GPU profile.
COMPACTION_WORKGROUP_SIZE :: u32(64)

@(private)
Vulkan_Compaction_State :: struct {
	pipeline:        rawptr,
	shader:          rawptr,
	sort_pipeline:   rawptr,
	sort_shader:     rawptr,
	shadow_pipeline: rawptr,
	shadow_shader:   rawptr,
	initialized:     bool,
}

@(private)
VULKAN_COMPACTION_STATE: Vulkan_Compaction_State

// Front-to-back opaque draw ordering (BF_GPU_FRONT_TO_BACK=0 disables for A/B).
@(private)
FRONT_TO_BACK_READ: bool
@(private)
FRONT_TO_BACK_ENABLED: bool

@(private)
front_to_back_enabled :: proc() -> bool {
	if !FRONT_TO_BACK_READ {
		FRONT_TO_BACK_READ = true
		FRONT_TO_BACK_ENABLED = true
		if raw := os.get_env_alloc("BF_GPU_FRONT_TO_BACK", context.temp_allocator); len(raw) > 0 {
			v := strings.to_lower(strings.trim_space(raw), context.temp_allocator)
			FRONT_TO_BACK_ENABLED = !(v == "0" || v == "off" || v == "false")
		}
	}
	return FRONT_TO_BACK_ENABLED
}

@(private)
SHADOW_COMPACT_READ: bool
@(private)
SHADOW_COMPACT_ENABLED: bool

// Per-layer shadow compaction (BF_GPU_SHADOW_COMPACT=0 falls back to the shared
// shadow regions for A/B runs).
@(private)
shadow_compaction_enabled :: proc() -> bool {
	if !SHADOW_COMPACT_READ {
		SHADOW_COMPACT_READ = true
		SHADOW_COMPACT_ENABLED = true
		if raw := os.get_env_alloc("BF_GPU_SHADOW_COMPACT", context.temp_allocator); len(raw) > 0 {
			v := strings.to_lower(strings.trim_space(raw), context.temp_allocator)
			SHADOW_COMPACT_ENABLED = !(v == "0" || v == "off" || v == "false")
		}
	}
	return SHADOW_COMPACT_ENABLED
}

@(private)
SHADOW_LOD_FAR_ERROR_READ: bool
@(private)
SHADOW_LOD_FAR_ERROR: f32 = 3.0

// Far-cascade shadow LOD error budget in shadow-map texels. Near cascades stay
// at 2.0; this only affects the far camera cascade and far layer. A same-build
// A/B can override it without recompiling.
@(private)
shadow_lod_far_error :: proc() -> f32 {
	if !SHADOW_LOD_FAR_ERROR_READ {
		SHADOW_LOD_FAR_ERROR_READ = true
		if raw := os.get_env_alloc("BF_GPU_SHADOW_LOD_FAR_ERROR", context.temp_allocator); len(raw) > 0 {
			if v, ok := strconv.parse_f32(strings.trim_space(string(raw))); ok && v > 0 {
				SHADOW_LOD_FAR_ERROR = clamp(v, 0.5, 16.0)
			}
		}
	}
	return SHADOW_LOD_FAR_ERROR
}

@(private)
SHADOW_DYNAMIC_CULL_READ: bool
@(private)
SHADOW_DYNAMIC_CULL_ENABLED: bool
@(private)
SHADOW_LAYER_MASK_READ: bool
@(private)
SHADOW_LAYER_MASK_ENABLED: bool

// BF_GPU_SHADOW_LAYER_MASK=0 compacts every shadow layer like before the
// cached-layer mask, for same-build A/B runs.
@(private)
shadow_layer_mask_enabled :: proc() -> bool {
	if !SHADOW_LAYER_MASK_READ {
		SHADOW_LAYER_MASK_READ = true
		SHADOW_LAYER_MASK_ENABLED = true
		if raw := os.get_env_alloc("BF_GPU_SHADOW_LAYER_MASK", context.temp_allocator); len(raw) > 0 {
			v := strings.to_lower(strings.trim_space(raw), context.temp_allocator)
			SHADOW_LAYER_MASK_ENABLED = !(v == "0" || v == "off" || v == "false")
		}
	}
	return SHADOW_LAYER_MASK_ENABLED
}

// Non-solid (foliage/frond/animated) per-cascade culling; BF_GPU_SHADOW_DYNAMIC_CULL=0
// keeps the legacy camera-visible draw for parity checks.
@(private)
shadow_dynamic_cull_enabled :: proc() -> bool {
	if !SHADOW_DYNAMIC_CULL_READ {
		SHADOW_DYNAMIC_CULL_READ = true
		SHADOW_DYNAMIC_CULL_ENABLED = true
		if raw := os.get_env_alloc("BF_GPU_SHADOW_DYNAMIC_CULL", context.temp_allocator); len(raw) > 0 {
			v := strings.to_lower(strings.trim_space(raw), context.temp_allocator)
			SHADOW_DYNAMIC_CULL_ENABLED = !(v == "0" || v == "off" || v == "false")
		}
	}
	return SHADOW_DYNAMIC_CULL_ENABLED
}

@(private)
SHADOW_INSTANCE_CULL_READ: bool
@(private)
SHADOW_INSTANCE_CULL_ENABLED: bool

// Per-instance cascade culling for non-solid shadow casters: the cascade's
// shadow draw only renders the instances whose bounds intersect the cascade,
// copied into the descriptor's per-cascade shadow range. BF_GPU_SHADOW_INSTANCE_CULL=0
// restores drawing the whole camera-visible group in every cascade for A/B runs.
@(private)
shadow_instance_cull_enabled :: proc() -> bool {
	if !SHADOW_INSTANCE_CULL_READ {
		SHADOW_INSTANCE_CULL_READ = true
		SHADOW_INSTANCE_CULL_ENABLED = true
		if raw := os.get_env_alloc("BF_GPU_SHADOW_INSTANCE_CULL", context.temp_allocator); len(raw) > 0 {
			v := strings.to_lower(strings.trim_space(raw), context.temp_allocator)
			SHADOW_INSTANCE_CULL_ENABLED = !(v == "0" || v == "off" || v == "false")
		}
	}
	return SHADOW_INSTANCE_CULL_ENABLED
}

@(private)
SHADOW_BRANCH_SOLID_READ: bool
@(private)
SHADOW_BRANCH_SOLID_ENABLED: bool

// Opaque wind-caster slots (bark/trunks/roots) render through the solid
// depth-only shadow pipeline instead of the alpha-test foliage one.
// BF_GPU_SHADOW_BRANCH_SOLID=0 keeps them in the foliage region for A/B runs.
@(private)
shadow_branch_solid_enabled :: proc() -> bool {
	if !SHADOW_BRANCH_SOLID_READ {
		SHADOW_BRANCH_SOLID_READ = true
		SHADOW_BRANCH_SOLID_ENABLED = true
		if raw := os.get_env_alloc("BF_GPU_SHADOW_BRANCH_SOLID", context.temp_allocator); len(raw) > 0 {
			v := strings.to_lower(strings.trim_space(raw), context.temp_allocator)
			SHADOW_BRANCH_SOLID_ENABLED = !(v == "0" || v == "off" || v == "false")
		}
	}
	return SHADOW_BRANCH_SOLID_ENABLED
}

@(private)
SHADOW_DYNAMIC_LOD_READ: bool
@(private)
SHADOW_DYNAMIC_LOD_ENABLED: bool

// Wind foliage/wood casters drop to a coarser baked LOD in far shadow layers
// when the shadow texel budget allows (same error budget as solid casters).
// BF_GPU_SHADOW_DYNAMIC_LOD=0 keeps every cascade at the camera LOD for A/B.
@(private)
shadow_dynamic_lod_enabled :: proc() -> bool {
	if !SHADOW_DYNAMIC_LOD_READ {
		SHADOW_DYNAMIC_LOD_READ = true
		SHADOW_DYNAMIC_LOD_ENABLED = true
		if raw := os.get_env_alloc("BF_GPU_SHADOW_DYNAMIC_LOD", context.temp_allocator); len(raw) > 0 {
			v := strings.to_lower(strings.trim_space(raw), context.temp_allocator)
			SHADOW_DYNAMIC_LOD_ENABLED = !(v == "0" || v == "off" || v == "false")
		}
	}
	return SHADOW_DYNAMIC_LOD_ENABLED
}

@(private)
LEAF_CLUSTER_SHADOW_READ: bool
@(private)
LEAF_CLUSTER_SHADOW_ENABLED: bool

// Leaf clusters cast shadows as one proxy card per cluster instead of every
// leaf element ("leaves_shadow" slot). BF_GPU_LEAF_CLUSTER_SHADOW=0 replays the
// per-leaf caster path on the same assets for A/B runs.
@(private)
leaf_cluster_shadow_enabled :: proc() -> bool {
	if !LEAF_CLUSTER_SHADOW_READ {
		LEAF_CLUSTER_SHADOW_READ = true
		LEAF_CLUSTER_SHADOW_ENABLED = true
		if raw := os.get_env_alloc("BF_GPU_LEAF_CLUSTER_SHADOW", context.temp_allocator); len(raw) > 0 {
			v := strings.to_lower(strings.trim_space(raw), context.temp_allocator)
			LEAF_CLUSTER_SHADOW_ENABLED = !(v == "0" || v == "off" || v == "false")
		}
	}
	return LEAF_CLUSTER_SHADOW_ENABLED
}

// Host-visible compact draw-count readback: one slot per frame in flight, one u32
// per material class. The host samples a slot it is about to reuse (one frame old).
Compact_Count_Slot :: struct {
	buffer: Vulkan_Buffer,
	mapped: [^]u32,
}

@(private)
VULKAN_COMPACT_COUNT_STATE: struct {
	slots:       [MAX_FRAMES_IN_FLIGHT]Compact_Count_Slot,
	initialized: bool,
}

@(private)
LATEST_COMPACT_DRAW_COUNT: u32

@(private)
LATEST_COMPACT_DRAW_COUNT_VALID: bool

@(private)
vulkan_compact_count_init :: proc() -> bool {
	state := &VULKAN_COMPACT_COUNT_STATE
	if state.initialized do return true
	if BF_GPU_STATE.vulkan.device == nil || BF_GPU_STATE.vulkan.allocator == nil do return false

	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		buf, ok := vulkan_create_buffer(
			vk.DeviceSize(size_of(u32) * int(COMPACT_DRAW_CLASS_COUNT)),
			{.TRANSFER_DST, .STORAGE_BUFFER},
			.CPU_ONLY,
		)
		if !ok do return false

		mapped: rawptr
		if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, buf.allocation, &mapped) != .SUCCESS || mapped == nil {
			vulkan_destroy_buffer_now(&buf)
			return false
		}
		write := cast([^]u32)mapped
		for c in 0 ..< int(COMPACT_DRAW_CLASS_COUNT) do write[c] = 0

		state.slots[i] = Compact_Count_Slot {
			buffer = buf,
			mapped = write,
		}
	}
	state.initialized = true
	return true
}

@(private)
vulkan_compact_count_shutdown :: proc() {
	state := &VULKAN_COMPACT_COUNT_STATE
	for &slot in state.slots {
		if slot.mapped != nil && slot.buffer.allocation != nil && BF_GPU_STATE.vulkan.allocator != nil {
			vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, slot.buffer.allocation)
		}
		if slot.buffer.buffer != {} {
			vulkan_destroy_buffer_now(&slot.buffer)
		}
		slot = {}
	}
	state^ = {}
	LATEST_COMPACT_DRAW_COUNT = 0
	LATEST_COMPACT_DRAW_COUNT_VALID = false
}

// Copies the slot's final compact count; call after that slot's submission completed.
vulkan_compact_count_sample :: proc(slot: int) {
	state := &VULKAN_COMPACT_COUNT_STATE
	if !state.initialized || slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return
	mapped := state.slots[slot].mapped
	if mapped == nil do return
	total: u32 = 0
	for c in 0 ..< int(MATERIAL_COMPACT_CLASS_COUNT) do total += mapped[c]
	LATEST_COMPACT_DRAW_COUNT = total
	LATEST_COMPACT_DRAW_COUNT_VALID = true
}

vulkan_compact_count_latest :: proc() -> (u32, bool) {
	return LATEST_COMPACT_DRAW_COUNT, LATEST_COMPACT_DRAW_COUNT_VALID
}

vulkan_compaction_init :: proc() -> bool {
	state := &VULKAN_COMPACTION_STATE
	if state.initialized do return true
	if BF_GPU_STATE.vulkan.device == nil do return false
	if !vulkan_descriptor_initialized() do return false

	cpath := strings.clone_to_cstring(COMPACTION_SHADER_PATH, context.temp_allocator)
	shader := vulkan_backend_compile_shader_impl(cpath, "compute")
	if shader == nil {
		log.errorf("[BF_GPU/Vulkan] compaction: failed to compile %s", COMPACTION_SHADER_PATH)
		return false
	}

	layouts := vulkan_descriptor_pipeline_layouts()
	// Wavefront-sized workgroup (local_size_x_id = 0).
	workgroup := vulkan_compute_workgroup(COMPACTION_WORKGROUP_SIZE)
	workgroup_entry := [1]vk.SpecializationMapEntry {
		{constantID = COMPUTE_WORKGROUP_SPEC_ID, offset = 0, size = size_of(u32)},
	}
	desc := Compute_Pipeline_Description {
		name                   = COMPACTION_SHADER_PATH,
		compute_shader         = shader,
		push_constant_size     = u32(size_of(u64)), // scratch param pointer
		descriptor_set_layouts = layouts,
		specialization_entries = workgroup_entry[:],
		specialization_data    = rawptr(&workgroup),
		specialization_size    = size_of(u32),
	}
	pipeline := vulkan_create_compute_pipeline(&desc)
	if pipeline == nil {
		log.error("[BF_GPU/Vulkan] compaction: pipeline build failed")
		vulkan_backend_destroy_shader_impl(shader)
		return false
	}

	state.pipeline = pipeline
	state.shader = shader

	// Optional front-to-back sort. A failed build leaves the list in compaction order.
	if sort_shader := vulkan_backend_compile_shader_impl(
		strings.clone_to_cstring(SORT_COMPACT_SHADER_PATH, context.temp_allocator), "compute",
	); sort_shader != nil {
		sdesc := Compute_Pipeline_Description {
			name                   = SORT_COMPACT_SHADER_PATH,
			compute_shader         = sort_shader,
			push_constant_size     = u32(size_of(PC_Sort_Compact)),
			descriptor_set_layouts = layouts,
		}
		if sp := vulkan_create_compute_pipeline(&sdesc); sp != nil {
			state.sort_pipeline = sp
			state.sort_shader = sort_shader
		} else {
			log.error("[BF_GPU/Vulkan] front-to-back sort pipeline build failed")
			vulkan_backend_destroy_shader_impl(sort_shader)
		}
	} else {
		log.warnf("[BF_GPU/Vulkan] compaction: failed to compile %s; front-to-back disabled", SORT_COMPACT_SHADER_PATH)
	}

	if shadow_shader := vulkan_backend_compile_shader_impl(
		strings.clone_to_cstring(SHADOW_COMPACTION_SHADER_PATH, context.temp_allocator), "compute",
	); shadow_shader != nil {
		sdesc := Compute_Pipeline_Description {
			name                   = SHADOW_COMPACTION_SHADER_PATH,
			compute_shader         = shadow_shader,
			push_constant_size     = u32(size_of(u64)), // scratch param pointer
			descriptor_set_layouts = layouts,
		}
		if sp := vulkan_create_compute_pipeline(&sdesc); sp != nil {
			state.shadow_pipeline = sp
			state.shadow_shader = shadow_shader
		} else {
			log.error("[BF_GPU/Vulkan] shadow compaction pipeline build failed")
			vulkan_backend_destroy_shader_impl(shadow_shader)
		}
	} else {
		log.warnf("[BF_GPU/Vulkan] compaction: failed to compile %s; shadow per-cascade culling disabled", SHADOW_COMPACTION_SHADER_PATH)
	}

	state.initialized = true
	if !vulkan_compact_count_init() {
		log.warn("[BF_GPU/Vulkan] compaction count readback unavailable; diagnostics report no compact draws")
	}
	log.info("[BF_GPU/Vulkan] draw compaction pipeline initialized")
	return true
}

vulkan_compaction_shutdown :: proc() {
	state := &VULKAN_COMPACTION_STATE
	if state.shadow_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(state.shadow_pipeline)
	}
	if state.shadow_shader != nil {
		vulkan_backend_destroy_shader_impl(state.shadow_shader)
	}
	if state.sort_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(state.sort_pipeline)
	}
	if state.sort_shader != nil {
		vulkan_backend_destroy_shader_impl(state.sort_shader)
	}
	if state.pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(state.pipeline)
	}
	if state.shader != nil {
		vulkan_backend_destroy_shader_impl(state.shader)
	}
	state^ = Vulkan_Compaction_State{}
	vulkan_compact_count_shutdown()
}

vulkan_compaction_initialized :: proc() -> bool {
	return VULKAN_COMPACTION_STATE.initialized
}

// Reports whether the compact-draw path is opted in (BF_GPU_COMPACT_DRAWS=0 disables).
@(private)
vulkan_compaction_enabled :: proc() -> bool {
	env := os.get_env_alloc("BF_GPU_COMPACT_DRAWS", context.temp_allocator)
	if len(env) == 0 do return true
	return !(env == "0" || env == "off" || env == "false")
}

// Whether this frame's draws come from the compact list (CPU bridge / failed
// pipeline / BF_GPU_COMPACT_DRAWS=0 keep the sparse path).
indirect_count_compaction_active :: proc(frame: ^Frame_Context_State) -> bool {
	if frame == nil do return false
	if BF_GPU_STATE.module.gpu.cpu_visibility do return false
	if !vulkan_compaction_enabled() do return false
	if !VULKAN_COMPACTION_STATE.initialized do return false
	if frame.buffers[Gpu_Buffer_Kind.Global_Compact_Indirect_Command].handle == 0 do return false
	if frame.buffers[Gpu_Buffer_Kind.Global_Compact_Draw_Count].handle == 0 do return false
	return true
}

@(private)
indirect_count_barrier :: proc(
	cmd: vk.CommandBuffer,
	src_stage: vk.PipelineStageFlags2,
	src_access: vk.AccessFlags2,
	dst_stage: vk.PipelineStageFlags2,
	dst_access: vk.AccessFlags2,
) {
	barrier := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = src_stage,
		srcAccessMask = src_access,
		dstStageMask  = dst_stage,
		dstAccessMask = dst_access,
	}
	dep := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd, &dep)
}

// Records the compaction dispatch after culling and before shadow / traditional.
// `on_compute` selects barrier source stages valid on a compute-only queue.
vulkan_record_compaction :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	gpu: ^GPU_Scene,
	on_compute: bool,
) -> bool {
	if cmd_buffer == {} || frame == nil || gpu == nil do return false
	if gpu.cpu_visibility do return true
	if !VULKAN_COMPACTION_STATE.initialized do return true

	group_count := gpu.frame_draw_group_count
	if group_count == 0 do return true

	// Defensive: never dispatch past the table or compact capacities.
	group_count = u32(min(u64(group_count), frame.buffers[Gpu_Buffer_Kind.Global_Draw_Group].capacity))
	compact_capacity := min(
		frame.buffers[Gpu_Buffer_Kind.Global_Compact_Indirect_Command].capacity,
		frame.buffers[Gpu_Buffer_Kind.Global_Compact_Indirect_Command_Descriptor].capacity,
	)
	compact_class_capacity := compact_draw_class_capacity(compact_capacity)
	if group_count == 0 do return true

	pipeline, layout := vulkan_pipeline_vk(VULKAN_COMPACTION_STATE.pipeline)
	if pipeline == {} || layout == {} do return true

	indirect_handle := frame.buffers[Gpu_Buffer_Kind.Global_Indirect_Command].handle
	compact_handle := frame.buffers[Gpu_Buffer_Kind.Global_Compact_Indirect_Command].handle
	descriptor_handle := frame.buffers[Gpu_Buffer_Kind.Global_Compact_Indirect_Command_Descriptor].handle
	count_handle := frame.buffers[Gpu_Buffer_Kind.Global_Compact_Draw_Count].handle
	group_handle := frame.buffers[Gpu_Buffer_Kind.Global_Draw_Group].handle

	indirect_entry, indirect_ok := VULKAN_BUFFER_MAP[indirect_handle]
	compact_entry, compact_ok := VULKAN_BUFFER_MAP[compact_handle]
	descriptor_entry, descriptor_ok := VULKAN_BUFFER_MAP[descriptor_handle]
	count_entry, count_ok := VULKAN_BUFFER_MAP[count_handle]
	group_entry, group_ok := VULKAN_BUFFER_MAP[group_handle]
	if !indirect_ok || !compact_ok || !descriptor_ok || !count_ok || !group_ok do return true
	if indirect_entry == nil || compact_entry == nil || descriptor_entry == nil || count_entry == nil || group_entry == nil {
		return true
	}

	// The draw-count buffer is reset by a transfer clear. Make earlier accesses
	// (depth prepass, this pass's own copy/fill) visible to the CLEAR write first;
	// the fill executes at CLEAR, so that stage must be in the masks.
	reset_src_stage: vk.PipelineStageFlags2 = {.COMPUTE_SHADER, .ALL_TRANSFER, .CLEAR}
	reset_src_access: vk.AccessFlags2 = {.SHADER_READ, .SHADER_WRITE, .TRANSFER_READ, .TRANSFER_WRITE}
	if !on_compute {
		reset_src_stage += {.DRAW_INDIRECT}
		reset_src_access += {.INDIRECT_COMMAND_READ}
	}
	indirect_count_barrier(cmd_buffer, reset_src_stage, reset_src_access, {.CLEAR, .ALL_TRANSFER}, {.TRANSFER_WRITE})

	// Reset per-class dense counts as a transfer op so no thread races the reset.
	vulkan_cmd_fill_buffer(cmd_buffer, count_entry.buffer, 0, vk.DeviceSize(4 * COMPACT_DRAW_CLASS_COUNT), 0)
	indirect_count_barrier(cmd_buffer, {.CLEAR, .ALL_TRANSFER}, {.TRANSFER_WRITE}, {.COMPUTE_SHADER}, {.SHADER_READ, .SHADER_WRITE})

	// Make the culling chain's indirect-command writes visible to this pass.
	vulkan_culling_barrier_compute_to_compute(cmd_buffer)

	pc := PC_Draw_Compaction {
		indirect_command_buffer_addr   = u64(indirect_entry.device_address),
		compact_command_buffer_addr    = u64(compact_entry.device_address),
		compact_descriptor_buffer_addr = u64(descriptor_entry.device_address),
		compact_count_buffer_addr      = u64(count_entry.device_address),
		draw_group_buffer_addr         = u64(group_entry.device_address),
		group_count                    = group_count,
		compact_class_capacity         = u32(compact_class_capacity),
	}

	vk.CmdBindPipeline(cmd_buffer, .COMPUTE, pipeline)

	// The shader uses buffer device addresses only; bind the sets anyway so a
	// bindless declaration never sees an unbound set.
	fid := int(BF_GPU_STATE.vulkan.frame_index)
	if fid >= 0 && fid < MAX_FRAMES_IN_FLIGHT {
		vulkan_descriptor_bind_sets(cmd_buffer, .COMPUTE, layout, 0, 3, fid, true)
	}

	if !vulkan_push_scratch_params(cmd_buffer, layout, {.COMPUTE}, &pc, size_of(PC_Draw_Compaction)) {
		return false
	}

	workgroup := vulkan_compute_workgroup(COMPACTION_WORKGROUP_SIZE)
	groups := (group_count + workgroup - 1) / workgroup
	vk.CmdDispatch(cmd_buffer, groups, 1, 1)

	// Per-layer shadow compaction writes the shadow draw lists the shadow pass
	// consumes. It reads the camera sparse commands and culling outputs, not the
	// main compact result.
	if VULKAN_COMPACTION_STATE.shadow_pipeline != nil && shadow_compaction_enabled() {
		shadow_cmd_handle := frame.buffers[Gpu_Buffer_Kind.Global_Shadow_Compact_Indirect_Command].handle
		shadow_count_handle := frame.buffers[Gpu_Buffer_Kind.Global_Shadow_Compact_Draw_Count].handle
		shadow_cmd_entry, shadow_cmd_ok := VULKAN_BUFFER_MAP[shadow_cmd_handle]
		shadow_count_entry, shadow_count_ok := VULKAN_BUFFER_MAP[shadow_count_handle]
		fc_addr := frame.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr
		spipeline, slayout := vulkan_pipeline_vk(VULKAN_COMPACTION_STATE.shadow_pipeline)
		if shadow_cmd_ok && shadow_count_ok && shadow_cmd_entry != nil && shadow_count_entry != nil &&
		   shadow_cmd_entry.buffer != {} && shadow_count_entry.buffer != {} && fc_addr != 0 &&
		   spipeline != {} && slayout != {} {
			indirect_count_barrier(cmd_buffer, {.COMPUTE_SHADER}, {.SHADER_WRITE}, {.CLEAR, .ALL_TRANSFER}, {.TRANSFER_WRITE})
			vulkan_cmd_fill_buffer(cmd_buffer, shadow_count_entry.buffer, 0, vk.DeviceSize(4 * SHADOW_COMPACT_CLASS_COUNT), 0)
			indirect_count_barrier(cmd_buffer, {.CLEAR, .ALL_TRANSFER}, {.TRANSFER_WRITE}, {.COMPUTE_SHADER}, {.SHADER_READ, .SHADER_WRITE})
			vulkan_culling_barrier_compute_to_compute(cmd_buffer)

			vk.CmdBindPipeline(cmd_buffer, .COMPUTE, spipeline)
			if fid >= 0 && fid < MAX_FRAMES_IN_FLIGHT {
				vulkan_descriptor_bind_sets(cmd_buffer, .COMPUTE, slayout, 0, 3, fid, true)
			}
			// Layers the shadow pass will actually redraw this frame; cached layers
			// skip compaction too. Multi-pane views refit per pane after this pass,
			// so they keep all layers enabled.
			layer_mask: u32 = 0xFF
			if view_panes_frame_count() == 0 && VULKAN_SHADOW_STATE.prepared_valid && shadow_layer_mask_enabled() {
				layer_mask = 0
				if !VULKAN_SHADOW_STATE.prepared_skip {
					for i in 0 ..< SHADOW_LAYER_COUNT {
						if VULKAN_SHADOW_STATE.prepared_static_needs[i] ||
						   VULKAN_SHADOW_STATE.prepared_dynamic_needs[i] {
							layer_mask |= u32(1) << u32(i)
						}
					}
				}
			}
			spc := PC_Shadow_Compaction {
				camera_indirect_command_addr = u64(indirect_entry.device_address),
				shadow_command_addr          = u64(shadow_cmd_entry.device_address),
				compact_descriptor_addr      = u64(descriptor_entry.device_address),
				shadow_count_addr            = u64(shadow_count_entry.device_address),
				draw_group_addr              = u64(group_entry.device_address),
				frame_global_context_addr    = fc_addr,
				group_count                  = group_count,
				layer_count                  = u32(SHADOW_LAYER_COUNT),
				shadow_class_capacity        = SHADOW_COMPACT_CLASS_CAPACITY,
				shadow_descriptor_base       = SHADOW_COMPACT_DESCRIPTOR_BASE,
				far_error                    = shadow_lod_far_error(),
				// Bit 0: per-group cascade cull; bit 1: per-instance cascade cull
				// (writes the descriptor's per-cascade instance range); bit 2: opaque
				// wind casters render in the solid-pipeline branch region; bit 3:
				// foliage/wood casters may drop to a coarser LOD per cascade.
				dynamic_cull                 = (shadow_dynamic_cull_enabled() ? 1 : 0) |
					(shadow_instance_cull_enabled() ? 2 : 0) |
					(shadow_branch_solid_enabled() ? 4 : 0) |
					(shadow_dynamic_lod_enabled() ? 8 : 0) |
					((layer_mask & 0xFF) << 8),
			}
			if layer_mask != 0 &&
			   vulkan_push_scratch_params(cmd_buffer, slayout, {.COMPUTE}, &spc, size_of(PC_Shadow_Compaction)) {
				vk.CmdDispatch(cmd_buffer, groups, u32(SHADOW_LAYER_COUNT), 1)
			}
		}
	}

	// Front-to-back reorder of opaque regions; counts are unchanged (a permutation).
	// When the HZB depth prepass already filled scene depth, opaque order no longer
	// changes overdraw and reordering only hurts draw locality, so skip it.
	if VULKAN_COMPACTION_STATE.sort_pipeline != nil && front_to_back_enabled() &&
	   !vulkan_traditional_hzb_prepass_available() {
		vulkan_culling_barrier_compute_to_compute(cmd_buffer)
		sort_pipeline, sort_layout := vulkan_pipeline_vk(VULKAN_COMPACTION_STATE.sort_pipeline)
		if sort_pipeline != {} && sort_layout != {} {
			vk.CmdBindPipeline(cmd_buffer, .COMPUTE, sort_pipeline)
			if fid >= 0 && fid < MAX_FRAMES_IN_FLIGHT {
				vulkan_descriptor_bind_sets(cmd_buffer, .COMPUTE, sort_layout, 0, 3, fid, true)
			}
			spc := PC_Sort_Compact {
				frame_global_context_buffer_addr = frame.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
				compact_command_buffer_addr      = u64(compact_entry.device_address),
				compact_descriptor_buffer_addr   = u64(descriptor_entry.device_address),
				compact_count_buffer_addr        = u64(count_entry.device_address),
				compact_class_capacity           = u32(compact_class_capacity),
			}
			vk.CmdPushConstants(
				cmd_buffer, sort_layout, {.COMPUTE}, 0, u32(size_of(PC_Sort_Compact)), cast([^]u8)&spc,
			)
			vk.CmdDispatch(cmd_buffer, SORTED_COMPACT_CLASS_COUNT, 1, 1)
			vulkan_culling_barrier_compute_to_compute(cmd_buffer)
		}
	}

	// Publish the dense count to the host-visible diagnostic slot; the compute
	// -> transfer barrier must precede the copy.
	count_state := &VULKAN_COMPACT_COUNT_STATE
	frame_slot := int(BF_GPU_STATE.vulkan.frame_index)
	if count_state.initialized && frame_slot >= 0 && frame_slot < MAX_FRAMES_IN_FLIGHT {
		host_buffer := count_state.slots[frame_slot].buffer.buffer
		if host_buffer != {} {
			indirect_count_barrier(cmd_buffer, {.COMPUTE_SHADER}, {.SHADER_WRITE}, {.TRANSFER}, {.TRANSFER_READ})

			copy := vk.BufferCopy {
				srcOffset = 0,
				dstOffset = 0,
				size      = vk.DeviceSize(size_of(u32) * int(COMPACT_DRAW_CLASS_COUNT)),
			}
			vk.CmdCopyBuffer(cmd_buffer, count_entry.buffer, host_buffer, 1, &copy)
		}
	}
	return true
}
