// BF_GPU/Vk_Anim.odin
//
// Per-instance animation blend resolution. One dispatch per frame: each
// invocation resolves one render slot's authored blend program into the packed
// clip slots the palette pass samples. Runs in the leading compute segment just
// before the palette pass; the trailing compute barrier publishes the writes.

package BF_GPU

import "core:log"
import "core:strings"
import vk "vendor:vulkan"

ANIM_BLEND_SHADER_PATH :: "Passes/Animation/AnimBlend.comp"
ANIM_BLEND_LOCAL_SIZE :: u32(64)

// PC_Anim_Blend mirrors AnimBlend.comp's push constant block. Buffer
// references are 8-byte device addresses on the host too.
PC_Anim_Blend :: struct {
	params:    u64,
	instances: u64,
	count:     u32,
}

@(private)
Vulkan_Anim_State :: struct {
	pipeline:    rawptr,
	shader:      rawptr,
	initialized: bool,
}

@(private)
VULKAN_ANIM_STATE: Vulkan_Anim_State

vulkan_anim_init :: proc() -> bool {
	state := &VULKAN_ANIM_STATE
	if state.initialized do return true
	if BF_GPU_STATE.vulkan.device == nil do return false

	path := strings.clone_to_cstring(ANIM_BLEND_SHADER_PATH, context.temp_allocator)
	shader := vulkan_backend_compile_shader_impl(path, "compute")
	if shader == nil {
		log.errorf("[BF_GPU/Vulkan] anim: failed to compile %s", ANIM_BLEND_SHADER_PATH)
		return false
	}

	desc := Compute_Pipeline_Description {
		name               = ANIM_BLEND_SHADER_PATH,
		compute_shader     = shader,
		push_constant_size = u32(size_of(PC_Anim_Blend)),
		// buffer_reference only; no descriptor sets.
		descriptor_set_layouts = nil,
	}
	pipeline := vulkan_create_compute_pipeline(&desc)
	if pipeline == nil {
		log.error("[BF_GPU/Vulkan] anim: pipeline build failed")
		vulkan_backend_destroy_shader_impl(shader)
		return false
	}

	state.pipeline = pipeline
	state.shader = shader
	state.initialized = true
	log.info("[BF_GPU/Vulkan] animation blend pipeline initialized")
	return true
}

vulkan_anim_shutdown :: proc() {
	state := &VULKAN_ANIM_STATE
	if state.pipeline != nil do vulkan_backend_destroy_pipeline_impl(state.pipeline)
	if state.shader != nil do vulkan_backend_destroy_shader_impl(state.shader)
	state^ = Vulkan_Anim_State{}
}

vulkan_anim_initialized :: proc() -> bool {
	return VULKAN_ANIM_STATE.initialized
}

@(private)
vulkan_anim_barrier :: proc(cmd_buffer: vk.CommandBuffer) {
	barrier := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.COMPUTE_SHADER},
		srcAccessMask = {.SHADER_WRITE},
		dstStageMask  = {.COMPUTE_SHADER},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
	}
	dep := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd_buffer, &dep)
}

// vulkan_anim_barrier_inputs orders the pass after the upload copy and any
// earlier compute writer, including the write-after-write case the upload's
// copy->read barrier does not name.
@(private)
vulkan_anim_barrier_inputs :: proc(cmd_buffer: vk.CommandBuffer) {
	barrier := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.COPY, .COMPUTE_SHADER},
		srcAccessMask = {.TRANSFER_WRITE, .SHADER_WRITE},
		dstStageMask  = {.COMPUTE_SHADER},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
	}
	dep := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd_buffer, &dep)
}

vulkan_anim_record :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	gpu: ^GPU_Scene,
) -> bool {
	if cmd_buffer == {} || frame == nil || gpu == nil do return true
	if !VULKAN_ANIM_STATE.initialized do return true

	count := gpu.skin_instance_count
	if count == 0 do return true

	params_entry, params_ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Anim_Params].handle]
	instance_entry, instance_ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Skin_Instance].handle]
	if !params_ok || !instance_ok do return true
	if params_entry == nil || instance_entry == nil do return true

	pipeline, layout := vulkan_pipeline_vk(VULKAN_ANIM_STATE.pipeline)
	if pipeline == {} || layout == {} do return true

	vulkan_anim_barrier_inputs(cmd_buffer)

	vk.CmdBindPipeline(cmd_buffer, .COMPUTE, pipeline)

	pc := PC_Anim_Blend {
		params    = u64(params_entry.device_address),
		instances = u64(instance_entry.device_address),
		count     = count,
	}
	vk.CmdPushConstants(cmd_buffer, layout, {.COMPUTE}, 0, u32(size_of(PC_Anim_Blend)), cast([^]u8)&pc)

	groups := (count + ANIM_BLEND_LOCAL_SIZE - 1) / ANIM_BLEND_LOCAL_SIZE
	if groups == 0 do groups = 1
	vk.CmdDispatch(cmd_buffer, groups, 1, 1)

	// Publish the resolved clip slots to the palette pass.
		vulkan_anim_barrier(cmd_buffer)
		return true
	}

	//* GPU state machine pass.

	ANIM_STATE_SHADER_PATH :: "Passes/Animation/AnimState.comp"

	// PC_Anim_State mirrors AnimState.comp's push constant block.
	PC_Anim_State :: struct {
		graphs:      u64,
		inputs:      u64,
		states:      u64,
		instances:   u64,
		count:       u32,
		carry:       u32,
		graph_count: u32,
		_pad:        u32,
		time:        f32,
		_pad2:       f32,
	}

	@(private)
	Vulkan_Anim_State_Machine :: struct {
		pipeline:    rawptr,
		shader:      rawptr,
		initialized: bool,
	}

	@(private)
	VULKAN_ANIM_SM: Vulkan_Anim_State_Machine

	// VULKAN_ANIM_SM_CARRIED records whether the runtime state buffer holds a valid
	// previous frame; the copy is skipped on the first use.
	@(private)
	VULKAN_ANIM_SM_CARRIED: bool

	// VULKAN_ANIM_SM_PENDING is true when the state pass dispatched this frame. The
	// compute / graphics submit reads it to order the state buffer behind the prior
	// submission before the carry-forward copy or the in-place update.
	@(private)
	VULKAN_ANIM_SM_PENDING: bool

	vulkan_anim_begin_frame :: proc() {
		VULKAN_ANIM_SM_PENDING = false
	}

	vulkan_anim_sm_init :: proc() -> bool {
		state := &VULKAN_ANIM_SM
		if state.initialized do return true
		if BF_GPU_STATE.vulkan.device == nil do return false

		path := strings.clone_to_cstring(ANIM_STATE_SHADER_PATH, context.temp_allocator)
		shader := vulkan_backend_compile_shader_impl(path, "compute")
		if shader == nil {
			log.errorf("[BF_GPU/Vulkan] anim state: failed to compile %s", ANIM_STATE_SHADER_PATH)
			return false
		}
		desc := Compute_Pipeline_Description {
			name                   = ANIM_STATE_SHADER_PATH,
			compute_shader         = shader,
			push_constant_size     = u32(size_of(u64)), // scratch param pointer
			descriptor_set_layouts = nil,
		}
		pipeline := vulkan_create_compute_pipeline(&desc)
		if pipeline == nil {
			log.error("[BF_GPU/Vulkan] anim state: pipeline build failed")
			vulkan_backend_destroy_shader_impl(shader)
			return false
		}
		state.pipeline = pipeline
		state.shader = shader
		state.initialized = true
		log.info("[BF_GPU/Vulkan] animation state pipeline initialized")
		return true
	}

	vulkan_anim_sm_shutdown :: proc() {
		state := &VULKAN_ANIM_SM
		if state.pipeline != nil do vulkan_backend_destroy_pipeline_impl(state.pipeline)
		if state.shader != nil do vulkan_backend_destroy_shader_impl(state.shader)
		state^ = Vulkan_Anim_State_Machine{}
		VULKAN_ANIM_SM_CARRIED = false
		VULKAN_ANIM_SM_PENDING = false
	}

	vulkan_anim_sm_initialized :: proc() -> bool {
		return VULKAN_ANIM_SM.initialized
	}

	@(private)
	vulkan_anim_sm_barrier :: proc(
		cmd_buffer: vk.CommandBuffer,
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
		vk.CmdPipelineBarrier2(cmd_buffer, &dep)
	}

	vulkan_anim_sm_record :: proc(
		cmd_buffer: vk.CommandBuffer,
		frame: ^Frame_Context_State,
		gpu: ^GPU_Scene,
	) -> bool {
		if cmd_buffer == {} || frame == nil || gpu == nil do return true
		if !VULKAN_ANIM_SM.initialized do return true

		count := gpu.skin_instance_count
		if count == 0 || len(gpu.anim_graphs) == 0 do return true

		graph_entry, graph_ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Anim_Graph].handle]
		input_entry, input_ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Anim_State_Input].handle]
		state_entry, state_ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Anim_Runtime_State].handle]
		instance_entry, instance_ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Skin_Instance].handle]
		if !graph_ok || !input_ok || !state_ok || !instance_ok do return true
		if graph_entry == nil || input_entry == nil || state_entry == nil || instance_entry == nil {
			return true
		}

		copy_bytes := vk.DeviceSize(u64(count) * u64(size_of(Gpu_Anim_Runtime_State)))
		if state_entry.size < copy_bytes do return true

		pipeline, layout := vulkan_pipeline_vk(VULKAN_ANIM_SM.pipeline)
		if pipeline == {} || layout == {} do return true

		// Carry the persisted state forward. Double-buffered builds alternate the
		// physical buffer, so the previous frame's state lives in `buffers_other`.
		carry := VULKAN_ANIM_SM_CARRIED
		if carry && persistent_buffers_double_buffered() {
			src_entry := VULKAN_BUFFER_MAP[frame.buffers_other[Gpu_Buffer_Kind.Anim_Runtime_State].handle]
			if src_entry == nil || src_entry.size < copy_bytes {
				// The other physical buffer is stale (a resize); reinitialise.
				carry = false
			} else {
				vulkan_anim_sm_barrier(cmd_buffer, {.COMPUTE_SHADER}, {.SHADER_WRITE}, {.TRANSFER}, {.TRANSFER_READ, .TRANSFER_WRITE})
				region := vk.BufferCopy {
					size = copy_bytes,
				}
				vk.CmdCopyBuffer(cmd_buffer, src_entry.buffer, state_entry.buffer, 1, &region)
				vulkan_anim_sm_barrier(cmd_buffer, {.TRANSFER}, {.TRANSFER_WRITE}, {.COMPUTE_SHADER}, {.SHADER_READ, .SHADER_WRITE})
			}
		}

		vk.CmdBindPipeline(cmd_buffer, .COMPUTE, pipeline)

		pc := PC_Anim_State {
			graphs      = u64(graph_entry.device_address),
			inputs      = u64(input_entry.device_address),
			states      = u64(state_entry.device_address),
			instances   = u64(instance_entry.device_address),
			count       = count,
			carry       = carry ? 1 : 0,
			graph_count = u32(len(gpu.anim_graphs)),
			time        = gpu_skin_now(gpu),
		}
		if !vulkan_push_scratch_params(cmd_buffer, layout, {.COMPUTE}, &pc, size_of(PC_Anim_State)) {
			return false
		}

		groups := (count + ANIM_BLEND_LOCAL_SIZE - 1) / ANIM_BLEND_LOCAL_SIZE
		if groups == 0 do groups = 1
		vk.CmdDispatch(cmd_buffer, groups, 1, 1)

		// Publish the resolved slots and the carried state to the palette pass and
		// the next frame.
		vulkan_anim_sm_barrier(cmd_buffer, {.COMPUTE_SHADER}, {.SHADER_WRITE}, {.COMPUTE_SHADER}, {.SHADER_READ, .SHADER_WRITE})

		VULKAN_ANIM_SM_CARRIED = true
		VULKAN_ANIM_SM_PENDING = true
		return true
	}
