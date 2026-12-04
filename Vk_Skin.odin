// BF_GPU/Vk_Skin.odin
//
// Batched skinning palette pass. One compute dispatch per frame: one workgroup
// per skinned asset, each invocation composing one joint. The pass reads the
// Gpu_Skin_Model table plus the per-asset skeleton / clip payloads and writes
// the shared palette the vertex shader blends.

package BF_GPU

import "core:log"
import "core:strings"
import vk "vendor:vulkan"

SKIN_PALETTE_SHADER_PATH :: "Passes/Animation/SkinPalette.comp"

@(private)
Vulkan_Skin_State :: struct {
	pipeline:    rawptr,
	shader:      rawptr,
	initialized: bool,
}

@(private)
VULKAN_SKIN_STATE: Vulkan_Skin_State

vulkan_skin_init :: proc() -> bool {
	state := &VULKAN_SKIN_STATE
	if state.initialized do return true
	if VULKAN_STATE.device == nil do return false
	if !vulkan_descriptor_initialized() do return false

	path := strings.clone_to_cstring(SKIN_PALETTE_SHADER_PATH, context.temp_allocator)
	shader := vulkan_backend_compile_shader_impl(path, "compute")
	if shader == nil {
		log.errorf("[BF_GPU/Vulkan] skin: failed to compile %s", SKIN_PALETTE_SHADER_PATH)
		return false
	}

	// The push constant is the Gpu_Skin_Model table address (one buffer
	// reference, 8 bytes); the shader indexes it by gl_WorkGroupID.
	desc := Compute_Pipeline_Description {
		name                   = SKIN_PALETTE_SHADER_PATH,
		compute_shader         = shader,
		push_constant_size     = u32(size_of(u64)),
		descriptor_set_layouts = vulkan_descriptor_pipeline_layouts(),
	}
	pipeline := vulkan_create_compute_pipeline(&desc)
	if pipeline == nil {
		log.error("[BF_GPU/Vulkan] skin: pipeline build failed")
		vulkan_backend_destroy_shader_impl(shader)
		return false
	}

	state.pipeline = pipeline
	state.shader = shader
	state.initialized = true
	log.info("[BF_GPU/Vulkan] skin palette pipeline initialized")
	return true
}

vulkan_skin_shutdown :: proc() {
	state := &VULKAN_SKIN_STATE
	if state.pipeline != nil do vulkan_backend_destroy_pipeline_impl(state.pipeline)
	if state.shader != nil do vulkan_backend_destroy_shader_impl(state.shader)
	state^ = Vulkan_Skin_State{}
}

vulkan_skin_initialized :: proc() -> bool {
	return VULKAN_SKIN_STATE.initialized
}

// vulkan_skin_record dispatches one workgroup per skinned asset. Runs after the
// upload and before the traditional geometry pass, so the palette is current
// when the vertex shader reads it.
vulkan_skin_record :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	gpu: ^GPU_Scene,
) -> bool {
	if cmd_buffer == {} || frame == nil || gpu == nil do return true
	if !VULKAN_SKIN_STATE.initialized do return true

	model_count := u32(len(gpu.skin_models))
	if model_count == 0 do return true

	entry, found := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Skin_Model].handle]
	if !found || entry == nil || entry.device_address == 0 do return true

	pipeline, layout := vulkan_pipeline_vk(VULKAN_SKIN_STATE.pipeline)
	if pipeline == {} || layout == {} do return true

	vk.CmdBindPipeline(cmd_buffer, .COMPUTE, pipeline)

	// The shader reaches its resources through buffer device addresses, but
	// bind the sets so a statically-used bindless declaration never sees an
	// unbound set.
	fid := int(VULKAN_STATE.frame_index)
	if fid >= 0 && fid < MAX_FRAMES_IN_FLIGHT {
		vulkan_descriptor_bind_sets(cmd_buffer, .COMPUTE, layout, 0, 3, fid)
	}

	pc := u64(entry.device_address)
	vk.CmdPushConstants(cmd_buffer, layout, {.COMPUTE}, 0, u32(size_of(u64)), cast([^]u8)&pc)

	vk.CmdDispatch(cmd_buffer, model_count, 1, 1)
	return true
}
