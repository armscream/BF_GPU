// BF_GPU/Vk_Skin.odin
//
// Batched skinning palette pass. One dispatch per frame: workgroup Y selects a
// render slot, X covers 64 joints. The pass samples up to four clips per
// instance, blends the local TRS, composes the hierarchy and writes the
// instance's palette block.

package BF_GPU

import "core:log"
import "core:strings"
import vk "vendor:vulkan"

SKIN_PALETTE_SHADER_PATH :: "Passes/Animation/SkinPalette.comp"
SKIN_PALETTE_LOCAL_SIZE :: u32(64)

// PC_Skin_Palette mirrors the shader's push constant block. The trailing
// fields are 8-byte aligned in Odin, so the host size may exceed the shader's
// declared block; Vulkan only requires the range to cover it.
PC_Skin_Palette :: struct {
	models:          u64,
	clips:           u64,
	instances:       u64,
	palette:         u64,
	rig_instances:   u64,
	rig_bone_poses:  u64,
	rig_cpu_poses:   u64,
	slot_list:       u64,
	time:            f32,
	rig_valid:       u32,
	rig_gpu_enabled: u32,
	rig_bone_valid:  u32,
	rig_cpu_valid:   u32,
}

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
	if BF_GPU_STATE.vulkan.device == nil do return false
	if !vulkan_descriptor_initialized() do return false

	path := strings.clone_to_cstring(SKIN_PALETTE_SHADER_PATH, context.temp_allocator)
	shader := vulkan_backend_compile_shader_impl(path, "compute")
	if shader == nil {
		log.errorf("[BF_GPU/Vulkan] skin: failed to compile %s", SKIN_PALETTE_SHADER_PATH)
		return false
	}

	desc := Compute_Pipeline_Description {
		name                   = SKIN_PALETTE_SHADER_PATH,
		compute_shader         = shader,
		push_constant_size     = u32(size_of(u64)), // scratch param pointer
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

vulkan_skin_record :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	gpu: ^GPU_Scene,
) -> bool {
	if cmd_buffer == {} || frame == nil || gpu == nil do return true
	if !VULKAN_SKIN_STATE.initialized do return true

	dispatch_count := u32(len(gpu.skin_slot_list))
	if dispatch_count == 0 || gpu.skin_max_joints == 0 do return true

	model_entry, model_ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Skin_Model].handle]
	clip_entry, clip_ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Skin_Clip].handle]
	instance_entry, instance_ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Skin_Instance].handle]
	slot_entry, slot_ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Skin_Slot_List].handle]
	palette_entry, palette_ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Skin_Palette].handle]
	if !model_ok || !clip_ok || !instance_ok || !slot_ok || !palette_ok do return true
	if model_entry == nil || clip_entry == nil || instance_entry == nil || slot_entry == nil || palette_entry == nil {
		return true
	}

	pipeline, layout := vulkan_pipeline_vk(VULKAN_SKIN_STATE.pipeline)
	if pipeline == {} || layout == {} do return true

	vk.CmdBindPipeline(cmd_buffer, .COMPUTE, pipeline)

	fid := int(BF_GPU_STATE.vulkan.frame_index)
	if fid >= 0 && fid < MAX_FRAMES_IN_FLIGHT {
		vulkan_descriptor_bind_sets(cmd_buffer, .COMPUTE, layout, 0, 3, fid, true)
	}

	pc := PC_Skin_Palette {
		models    = u64(model_entry.device_address),
		clips     = u64(clip_entry.device_address),
		instances = u64(instance_entry.device_address),
		palette   = u64(palette_entry.device_address),
		slot_list = u64(slot_entry.device_address),
		time      = gpu_skin_now(gpu),
	}
	// Rig pose bridge addresses. rig_valid gates the shader's rig branch so a
	// scene without rigs never dereferences an unallocated buffer reference.
	if rig_inst_entry, rig_inst_ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Rig_Instance].handle];
	   rig_inst_ok && rig_inst_entry != nil {
		if gpu.rig_instance_count > 0 &&
		   u64(rig_inst_entry.size) >= u64(gpu.skin_instance_count) * size_of(Gpu_Rig_Instance) {
			pc.rig_valid = 1
			pc.rig_instances = u64(rig_inst_entry.device_address)
			if bone_entry, bone_ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Rig_Bone_Pose].handle];
			   bone_ok && bone_entry != nil {
				pc.rig_bone_valid = 1
				pc.rig_bone_poses = u64(bone_entry.device_address)
			}
			if cpu_entry, cpu_ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Rig_CPU_Pose].handle];
			   cpu_ok && cpu_entry != nil {
				pc.rig_cpu_valid = 1
				pc.rig_cpu_poses = u64(cpu_entry.device_address)
			}
		}
	}
	if vulkan_rig_initialized() do pc.rig_gpu_enabled = 1
	if !vulkan_push_scratch_params(cmd_buffer, layout, {.COMPUTE}, &pc, size_of(PC_Skin_Palette)) {
		return false
	}

	groups_x := (gpu.skin_max_joints + SKIN_PALETTE_LOCAL_SIZE - 1) / SKIN_PALETTE_LOCAL_SIZE
	if groups_x == 0 do groups_x = 1
	vk.CmdDispatch(cmd_buffer, groups_x, dispatch_count, 1)
	return true
}
