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
	if VULKAN_STATE.device == nil do return false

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
