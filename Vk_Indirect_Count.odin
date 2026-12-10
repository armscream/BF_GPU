// BF_GPU/Vk_Indirect_Count.odin
//
// GPU indirect-count rendering plumbing.
//
// DrawCompaction.comp walks the host-built draw group table, copies each
// non-empty candidate into .Global_Compact_Indirect_Command, writes the matching
// descriptor index into .Global_Compact_Indirect_Command_Descriptor and
// atomically bumps the material-class counter in .Global_Compact_Draw_Count.
// The compact lists are split into one region per Render_Material_Class; the
// opaque / transparent passes each draw only their region, the shadow and
// overdraw passes draw both. Counts and commands stay GPU-resident, and the
// vertex shader resolves its descriptor through compact_descriptor_index[
// gl_DrawID] so reordering cannot break gl_DrawID.
//
// The meshlet path draws .Global_Draw_Count through
// vkCmdDrawMeshTasksIndirectCountEXT. On the CPU visibility bridge or when the
// compaction pipeline failed, indirect_count_record_traditional keeps the sparse
// full-array vkCmdDrawIndexedIndirect; the CPU never reads a visibility value to
// decide a draw. Only the compact count readback is a one-frame-old diagnostics
// sample.

package BF_GPU

import "core:log"
import "core:os"
import "core:strings"

import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"

// Slots in the traditional region (VkDrawIndexedIndirectCommand) and the meshlet
// region (VkDrawMeshTasksIndirectCommandEXT) of .Global_Indirect_Command.
TR_TRADITIONAL_BUCKET_COUNT :: u32(4)
ML_MESHLET_BUCKET_COUNT      :: u32(4)

// Sentinal for "draw every material class" used by the shadow and overdraw
// passes, which need both opaque and transparent geometry. Opaque and
// transparent use 0 and 1, matching Render_Material_Class.
TR_DRAW_CLASS_ALL :: u32(COMPACT_DRAW_CLASS_COUNT)

// compact_draw_class_capacity is the number of commands each material-class
// region of .Global_Compact_Indirect_Command can hold given the buffer's total
// element capacity. The compaction pass and the draw passes must agree on
// this value; it is the shader's push-constant compactClassCapacity.
compact_draw_class_capacity :: #force_inline proc(total_capacity: u64) -> u64 {
	return total_capacity / u64(COMPACT_DRAW_CLASS_COUNT)
}

// compact_draw_class_region returns the element offset of a class's region.
// Out-of-range classes clamp to the last region, mirroring the shader.
compact_draw_class_region :: #force_inline proc(total_capacity: u64, material_class: u32) -> u64 {
	class := min(material_class, COMPACT_DRAW_CLASS_COUNT - 1)
	return u64(class) * compact_draw_class_capacity(total_capacity)
}

// compact_descriptor_class_base is the base the vertex shader adds to
// gl_DrawID when it resolves a compact descriptor. gl_DrawID restarts at zero
// for every class's indirect draw, so the descriptor list needs the same class
// region split as the command list.
compact_descriptor_class_base :: #force_inline proc(total_capacity: u64, material_class: u32) -> u32 {
	return u32(compact_draw_class_region(total_capacity, material_class))
}

@(private = "file")
TR_STRIDE_BYTES :: u32(size_of(GPU_Indirect_Command))

@(private = "file")
ML_STRIDE_BYTES :: u32(ML_INDIRECT_CMD_STRIDE_BYTES)

// Indirect_Count_Bucket snapshots the per-region stride + max-count values for
// one draw domain (tests validate command offsets and draw-call arguments).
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

// indirect_count_value_for returns the upper-bound maxDrawCount pushed into
// .Global_Draw_Count. The Vulkan draw reads the lower GPU-resident count from
// countBuffer and trims trailing no-op draws.
indirect_count_value_for :: proc(bucket: Indirect_Count_Bucket) -> u32 {
	return bucket.bucket_count
}

// indirect_count_compacted_count counts non-empty buckets in bucket_counts
// (the tighter host-side estimate for .Global_Draw_Count; the shader chain may
// tighten it further after frustum / LOD / HiZ rejection).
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

// indirect_count_compacted_count_traditional counts non-empty buckets in the
// traditional region (indices 0..3), capped so a smaller bucket_counts array
// cannot read past the end.
indirect_count_compacted_count_traditional :: proc(bucket_counts: []u32) -> u32 {
	view := bucket_counts
	if u32(len(view)) > TR_TRADITIONAL_BUCKET_COUNT {
		view = view[:TR_TRADITIONAL_BUCKET_COUNT]
	}
	return indirect_count_compacted_count(view, TR_TRADITIONAL_BUCKET_COUNT)
}

// indirect_count_compacted_count_meshlet counts non-empty buckets in the meshlet
// region (indices 4..7).
indirect_count_compacted_count_meshlet :: proc(bucket_counts: []u32) -> u32 {
	all := bucket_counts
	if u32(len(all)) >= GEOMETRY_BUCKET_COUNT {
		view := all[ML_BUCKET_MESHLET_FIRST:][:ML_MESHLET_BUCKET_COUNT]
		return indirect_count_compacted_count(view, ML_MESHLET_BUCKET_COUNT)
	}
	return 0
}

// indirect_count_record_traditional issues a vkCmdDrawIndexedIndirectCount over
// the compacted draw list, or the sparse full-array draw when compaction is
// unavailable. False means a precondition is unmet; the caller then skips the
// frame.
indirect_count_record_traditional :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	material_class: u32,
	// The caller's push-constant block, when it has one. The compact path
	// republishes it per material class so the vertex shader can add the
	// class region base to gl_DrawID.
	push_layout: vk.PipelineLayout = {},
	push_pc: ^PC_Traditional_Meshlet_Pass = nil,
) -> bool {
	if cmd_buffer == {} || frame == nil do return false
	if !vulkan_traditional_initialized() do return true

	if indirect_count_compaction_active(frame) {
		// The shadow and overdraw passes need every class.
		if material_class == TR_DRAW_CLASS_ALL {
			ok := true
			for class in u32(0) ..< COMPACT_DRAW_CLASS_COUNT {
				ok = indirect_count_record_traditional(cmd_buffer, frame, class, push_layout, push_pc) && ok
			}
			return ok
		}
		class := min(material_class, COMPACT_DRAW_CLASS_COUNT - 1)

		compact_handle := frame.buffers[Gpu_Buffer_Kind.Global_Compact_Indirect_Command].handle
		compact_entry, compact_ok := VULKAN_BUFFER_MAP[compact_handle]
		if !compact_ok || compact_entry == nil || compact_entry.buffer == {} {
			return true
		}
		count_handle := frame.buffers[Gpu_Buffer_Kind.Global_Compact_Draw_Count].handle
		count_entry, count_ok := VULKAN_BUFFER_MAP[count_handle]
		if !count_ok || count_entry == nil || count_entry.buffer == {} {
			return true
		}

		compact_capacity := frame.buffers[Gpu_Buffer_Kind.Global_Compact_Indirect_Command].capacity
		class_capacity := compact_draw_class_capacity(compact_capacity)
		max_draws := u32(MODULE_STATE_VALUE.gpu.frame_draw_group_count)
		max_draws = u32(min(u64(max_draws), class_capacity))
		if max_draws == 0 do return true

		// Each class draw restarts gl_DrawID at zero, so the shader needs the
		// class base added; without it the transparent draw resolves opaque
		// descriptors.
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

	// Sparse fallback (CPU visibility bridge or failed compaction): draw the
	// whole resident command array once; the fragment shader discards the other
	// class.
	indirect_handle := frame.buffers[Gpu_Buffer_Kind.Global_Indirect_Command].handle
	indirect_entry, indirect_ok := VULKAN_BUFFER_MAP[indirect_handle]
	if !indirect_ok || indirect_entry == nil || indirect_entry.buffer == {} {
		return true // no geometry; the reset + culling chain still ran upstream
	}

	// Every (mesh, lod) owns its own command slot, so non-empty slots are sparse.
	// Truncating to a GPU-resident "non-empty slot count" would drop models past
	// the first N slots; drawing the whole array costs a few dozen no-op commands
	// and is correct regardless of LOD.
	draw_count := u32(len(MODULE_STATE_VALUE.gpu.indirect_commands))
	if draw_count == 0 do return true
	if draw_count > 1024 do draw_count = 1024
	vk.CmdDrawIndexedIndirect(
		cmd_buffer,
		indirect_entry.buffer,
		0, // offset into .Global_Indirect_Command
		draw_count,
		TR_STRIDE_BYTES,
	)
	return true
}

// indirect_count_record_meshlet issues one vkCmdDrawMeshTasksIndirectEXT over
// the dense meshlet command list. A command whose groupCountX is 0 is a GPU
// no-op, so every resident (mesh, lod) range can be listed without a per-frame
// visibility readback. A no-op when meshlet state is uninitialised.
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

// The compaction compute pass walks the host-built draw group table in stable
// order, copying each non-empty candidate into the dense compact command buffer,
// writing the matching descriptor index and publishing the dense count.
COMPACTION_SHADER_PATH :: "Passes/Compaction/DrawCompaction.comp"
// Reorders the opaque compact regions front-to-back after compaction.
SORT_COMPACT_SHADER_PATH :: "Passes/Compaction/SortCompactDraws.comp"
// Fallback workgroup size; the actual value comes from the GPU profile.
COMPACTION_WORKGROUP_SIZE :: u32(64)

@(private)
Vulkan_Compaction_State :: struct {
	pipeline:      rawptr,
	shader:        rawptr,
	sort_pipeline: rawptr,
	sort_shader:   rawptr,
	initialized:   bool,
}

@(private)
VULKAN_COMPACTION_STATE: Vulkan_Compaction_State

// Front-to-back opaque draw ordering. On by default; BF_GPU_FRONT_TO_BACK=0
// disables it for A/B runs. Opaque order is output-independent, so the only
// observable change is fill / overdraw cost (a small win on dense scenes,
// ~neutral on Bistro where early-Z already rejects the non-discarding
// overdraw).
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

// Host-visible compact draw-count readback: one slot per frame in flight holding
// one u32 per material class. The host samples the sum of the slot it is about
// to reuse, so the value is one frame old.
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
	if VULKAN_STATE.device == nil || VULKAN_STATE.allocator == nil do return false

	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		buf, ok := vulkan_create_buffer(
			vk.DeviceSize(size_of(u32) * int(COMPACT_DRAW_CLASS_COUNT)),
			{.TRANSFER_DST, .STORAGE_BUFFER},
			.CPU_ONLY,
		)
		if !ok do return false

		mapped: rawptr
		if vma.MapMemory(VULKAN_STATE.allocator, buf.allocation, &mapped) != .SUCCESS || mapped == nil {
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
		if slot.mapped != nil && slot.buffer.allocation != nil && VULKAN_STATE.allocator != nil {
			vma.UnmapMemory(VULKAN_STATE.allocator, slot.buffer.allocation)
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

// vulkan_compact_count_sample copies the slot's final compact count into the
// package sample. Call only after that slot's graphics submission completed.
vulkan_compact_count_sample :: proc(slot: int) {
	state := &VULKAN_COMPACT_COUNT_STATE
	if !state.initialized || slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return
	mapped := state.slots[slot].mapped
	if mapped == nil do return
	total: u32 = 0
	for c in 0 ..< int(COMPACT_DRAW_CLASS_COUNT) do total += mapped[c]
	LATEST_COMPACT_DRAW_COUNT = total
	LATEST_COMPACT_DRAW_COUNT_VALID = true
}

vulkan_compact_count_latest :: proc() -> (u32, bool) {
	return LATEST_COMPACT_DRAW_COUNT, LATEST_COMPACT_DRAW_COUNT_VALID
}

vulkan_compaction_init :: proc() -> bool {
	state := &VULKAN_COMPACTION_STATE
	if state.initialized do return true
	if VULKAN_STATE.device == nil do return false
	if !vulkan_descriptor_initialized() do return false

	cpath := strings.clone_to_cstring(COMPACTION_SHADER_PATH, context.temp_allocator)
	shader := vulkan_backend_compile_shader_impl(cpath, "compute")
	if shader == nil {
		log.errorf("[BF_GPU/Vulkan] compaction: failed to compile %s", COMPACTION_SHADER_PATH)
		return false
	}

	layouts := vulkan_descriptor_pipeline_layouts()
	// Wavefront-sized workgroup (the shader declares local_size_x_id = 0).
	workgroup := vulkan_compute_workgroup(COMPACTION_WORKGROUP_SIZE)
	workgroup_entry := [1]vk.SpecializationMapEntry {
		{constantID = COMPUTE_WORKGROUP_SPEC_ID, offset = 0, size = size_of(u32)},
	}
	desc := Compute_Pipeline_Description {
		name                   = COMPACTION_SHADER_PATH,
		compute_shader         = shader,
		push_constant_size     = u32(size_of(PC_Draw_Compaction)),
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

	// Optional front-to-back sort pass. A failed build leaves the flag unset, so
	// the compact list keeps the compaction order.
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

	state.initialized = true
	if !vulkan_compact_count_init() {
		log.warn("[BF_GPU/Vulkan] compaction count readback unavailable; diagnostics report no compact draws")
	}
	log.info("[BF_GPU/Vulkan] draw compaction pipeline initialized")
	return true
}

vulkan_compaction_shutdown :: proc() {
	state := &VULKAN_COMPACTION_STATE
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

// vulkan_compaction_enabled reports whether the compact-draw path is opted in.
// Default-on; BF_GPU_COMPACT_DRAWS=0 (or off/false) keeps the sparse draw for
// A/B testing.
@(private)
vulkan_compaction_enabled :: proc() -> bool {
	env := os.get_env_alloc("BF_GPU_COMPACT_DRAWS", context.temp_allocator)
	if len(env) == 0 do return true
	return !(env == "0" || env == "off" || env == "false")
}

// indirect_count_compaction_active reports whether this frame's draws come from
// the compact list. The CPU visibility bridge and a failed compaction pipeline
// keep the sparse path, as does BF_GPU_COMPACT_DRAWS=0.
indirect_count_compaction_active :: proc(frame: ^Frame_Context_State) -> bool {
	if frame == nil do return false
	if MODULE_STATE_VALUE.gpu.cpu_visibility do return false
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

// vulkan_record_compaction records the compaction dispatch. Runs after the
// culling chain and before the shadow / traditional passes. `on_compute`
// selects a barrier source-stage set the recording queue family accepts
// (graphics stages such as DRAW_INDIRECT are illegal on a compute-only queue).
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

	// Defensive: never dispatch past the table or compact capacities the
	// upload pass seeded this frame.
	group_count = u32(min(u64(group_count), frame.buffers[Gpu_Buffer_Kind.Global_Draw_Group].capacity))
	compact_capacity := min(
		frame.buffers[Gpu_Buffer_Kind.Global_Compact_Indirect_Command].capacity,
		frame.buffers[Gpu_Buffer_Kind.Global_Compact_Indirect_Command_Descriptor].capacity,
	)
	compact_class_capacity := compact_draw_class_capacity(compact_capacity)
	group_count = u32(min(u64(group_count), compact_class_capacity))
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

	// The draw-count buffer is reset by a transfer clear. It was last touched
	// by an earlier pass (this frame's depth prepass DrawIndexedIndirectCount on
	// the graphics queue, or this pass's own transfer copy / fill on either
	// queue), so make those accesses visible to the CLEAR write first. The fill
	// executes at the CLEAR stage, so that stage must appear in the masks.
	reset_src_stage: vk.PipelineStageFlags2 = {.COMPUTE_SHADER, .ALL_TRANSFER, .CLEAR}
	reset_src_access: vk.AccessFlags2 = {.SHADER_READ, .SHADER_WRITE, .TRANSFER_READ, .TRANSFER_WRITE}
	if !on_compute {
		reset_src_stage += {.DRAW_INDIRECT}
		reset_src_access += {.INDIRECT_COMMAND_READ}
	}
	indirect_count_barrier(cmd_buffer, reset_src_stage, reset_src_access, {.CLEAR, .ALL_TRANSFER}, {.TRANSFER_WRITE})

	// Reset the per-class dense counts as a transfer op so no thread can race
	// the reset inside the dispatch.
	vk.CmdFillBuffer(cmd_buffer, count_entry.buffer, 0, vk.DeviceSize(4 * COMPACT_DRAW_CLASS_COUNT), 0)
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

	// The shader reaches through buffer device addresses only, but bind the
	// sets anyway so a statically-used bindless declaration never sees an
	// unbound set.
	fid := int(VULKAN_STATE.frame_index)
	if fid >= 0 && fid < MAX_FRAMES_IN_FLIGHT {
		vulkan_descriptor_bind_sets(cmd_buffer, .COMPUTE, layout, 0, 3, fid)
	}

	vk.CmdPushConstants(
		cmd_buffer,
		layout,
		{.COMPUTE},
		0,
		u32(size_of(PC_Draw_Compaction)),
		cast([^]u8)&pc,
	)

	workgroup := vulkan_compute_workgroup(COMPACTION_WORKGROUP_SIZE)
	groups := (group_count + workgroup - 1) / workgroup
	vk.CmdDispatch(cmd_buffer, groups, 1, 1)

	// Front-to-back reorder of the opaque compact regions. Runs after compaction
	// so it sees the dense commands and their resolved instance meta; the
	// per-class counts are unchanged (a permutation).
	if VULKAN_COMPACTION_STATE.sort_pipeline != nil && front_to_back_enabled() {
		vulkan_culling_barrier_compute_to_compute(cmd_buffer)
		sort_pipeline, sort_layout := vulkan_pipeline_vk(VULKAN_COMPACTION_STATE.sort_pipeline)
		if sort_pipeline != {} && sort_layout != {} {
			vk.CmdBindPipeline(cmd_buffer, .COMPUTE, sort_pipeline)
			if fid >= 0 && fid < MAX_FRAMES_IN_FLIGHT {
				vulkan_descriptor_bind_sets(cmd_buffer, .COMPUTE, sort_layout, 0, 3, fid)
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
			vk.CmdDispatch(cmd_buffer, COMPACT_DRAW_CLASS_COUNT, 1, 1)
			vulkan_culling_barrier_compute_to_compute(cmd_buffer)
		}
	}

	// Publish the dense count to the host-visible diagnostic slot; the compute
	// -> transfer barrier must precede the copy.
	count_state := &VULKAN_COMPACT_COUNT_STATE
	frame_slot := int(VULKAN_STATE.frame_index)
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
