// BF_GPU/Vk_Rig.odin
//
// Batched rig graph pose pass (Shaders/Passes/Animation/RigPose.comp).
//
// One base dispatch evaluates the animated world pose for every GPU-path rig
// slot, then one dispatch per command index runs that stage of the fixed GPU
// node library across all rigged slots. cpu_required graphs are skipped here;
// their CPU pose VM output is uploaded into Rig_CPU_Pose and read directly by
// SkinPalette.comp.

package BF_GPU

import "core:log"
import "core:strings"
import vk "vendor:vulkan"

RIG_POSE_SHADER_PATH :: "Passes/Animation/RigPose.comp"
RIG_POSE_LOCAL_SIZE :: u32(64)

// PC_Rig_Pose mirrors RigPose.comp's push constant block.
PC_Rig_Pose :: struct {
	graphs:         u64,
	chains:         u64,
	instances:      u64,
	poses:          u64,
	physics:        u64,
	queries:        u64,
	models:         u64,
	clips:          u64,
	skin_instances: u64,
	mode:           u32,
	command_index:  u32,
	max_commands:   u32,
	slot_count:     u32,
	max_joints:     u32,
	query_count:    u32,
	graph_count:    u32,
	time:           f32,
}

@(private)
Vulkan_Rig_State :: struct {
	pipeline:    rawptr,
	shader:      rawptr,
	initialized: bool,
}

@(private)
VULKAN_RIG_STATE: Vulkan_Rig_State

vulkan_rig_init :: proc() -> bool {
	state := &VULKAN_RIG_STATE
	if state.initialized do return true
	if BF_GPU_STATE.vulkan.device == nil do return false

	path := strings.clone_to_cstring(RIG_POSE_SHADER_PATH, context.temp_allocator)
	shader := vulkan_backend_compile_shader_impl(path, "compute")
	if shader == nil {
		log.errorf("[BF_GPU/Vulkan] rig: failed to compile %s", RIG_POSE_SHADER_PATH)
		return false
	}

	desc := Compute_Pipeline_Description {
		name                   = RIG_POSE_SHADER_PATH,
		compute_shader         = shader,
		push_constant_size     = u32(size_of(u64)), // scratch param pointer
		descriptor_set_layouts = nil,
	}
	pipeline := vulkan_create_compute_pipeline(&desc)
	if pipeline == nil {
		log.error("[BF_GPU/Vulkan] rig: pipeline build failed")
		vulkan_backend_destroy_shader_impl(shader)
		return false
	}

	state.pipeline = pipeline
	state.shader = shader
	state.initialized = true
	log.info("[BF_GPU/Vulkan] rig pose pipeline initialized")
	return true
}

vulkan_rig_shutdown :: proc() {
	state := &VULKAN_RIG_STATE
	if state.pipeline != nil do vulkan_backend_destroy_pipeline_impl(state.pipeline)
	if state.shader != nil do vulkan_backend_destroy_shader_impl(state.shader)
	state^ = Vulkan_Rig_State{}
}

vulkan_rig_initialized :: proc() -> bool {
	return VULKAN_RIG_STATE.initialized
}

@(private)
vulkan_rig_barrier :: proc(cmd_buffer: vk.CommandBuffer) {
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

@(private = "file")
vulkan_rig_push_pc :: proc(cmd: vk.CommandBuffer, layout: vk.PipelineLayout, pc: ^PC_Rig_Pose) -> bool {
	return vulkan_push_scratch_params(cmd, layout, {.COMPUTE}, pc, size_of(PC_Rig_Pose))
}

vulkan_rig_record :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame: ^Frame_Context_State,
	gpu: ^GPU_Scene,
) -> bool {
	if cmd_buffer == {} || frame == nil || gpu == nil do return true
	if !VULKAN_RIG_STATE.initialized do return true
	if gpu.rig_instance_count == 0 || gpu.skin_instance_count == 0 do return true

	graph_entry, graph_ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Rig_Graph].handle]
	instance_entry, instance_ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Rig_Instance].handle]
	bone_entry, bone_ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Rig_Bone_Pose].handle]
	model_entry, model_ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Skin_Model].handle]
	clip_entry, clip_ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Skin_Clip].handle]
	skin_instance_entry, skin_instance_ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Skin_Instance].handle]
	if !graph_ok || !instance_ok || !bone_ok || !model_ok || !clip_ok || !skin_instance_ok {
		return true
	}
	if graph_entry == nil || instance_entry == nil || bone_entry == nil ||
	   model_entry == nil || clip_entry == nil || skin_instance_entry == nil {
		return true
	}

	chain_entry, chain_ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Rig_Chain_Bones].handle]
	physics_entry, physics_ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Rig_Physics_Body].handle]
	query_entry, query_ok := VULKAN_BUFFER_MAP[frame.buffers[Gpu_Buffer_Kind.Rig_Query_Result].handle]

	pipeline, layout := vulkan_pipeline_vk(VULKAN_RIG_STATE.pipeline)
	if pipeline == {} || layout == {} do return true

	vk.CmdBindPipeline(cmd_buffer, .COMPUTE, pipeline)

	pc := PC_Rig_Pose {
		graphs         = u64(graph_entry.device_address),
		chains         = chain_ok && chain_entry != nil ? u64(chain_entry.device_address) : 0,
		instances      = u64(instance_entry.device_address),
		poses          = u64(bone_entry.device_address),
		physics        = physics_ok && physics_entry != nil ? u64(physics_entry.device_address) : 0,
		queries        = query_ok && query_entry != nil ? u64(query_entry.device_address) : 0,
		models         = u64(model_entry.device_address),
		clips          = u64(clip_entry.device_address),
		skin_instances = u64(skin_instance_entry.device_address),
		max_commands   = gpu.rig_max_commands,
		slot_count     = gpu.skin_instance_count,
		max_joints     = gpu.rig_max_joints,
		query_count    = u32(len(gpu.rig_query_results)),
		graph_count    = u32(len(gpu.rig_graphs)),
		time           = gpu_skin_now(gpu),
	}

	// Base pass: evaluate animated world matrices into Rig_Bone_Pose.
	if gpu.rig_max_joints > 0 && gpu.rig_bone_pose_joints > 0 {
		pc.mode = 0
		if !vulkan_rig_push_pc(cmd_buffer, layout, &pc) do return false
		groups_x := (gpu.rig_max_joints + RIG_POSE_LOCAL_SIZE - 1) / RIG_POSE_LOCAL_SIZE
		if groups_x == 0 do groups_x = 1
		vk.CmdDispatch(cmd_buffer, groups_x, gpu.skin_instance_count, 1)
		vulkan_rig_barrier(cmd_buffer)
	}

	// Command stages: one dispatch per command index across all rigged slots.
	command_groups := (gpu.skin_instance_count + RIG_POSE_LOCAL_SIZE - 1) / RIG_POSE_LOCAL_SIZE
	if command_groups == 0 do command_groups = 1
	pc.mode = 1
	for ci in 0 ..< gpu.rig_max_commands {
		pc.command_index = ci
		if !vulkan_rig_push_pc(cmd_buffer, layout, &pc) do return false
		vk.CmdDispatch(cmd_buffer, command_groups, 1, 1)
		vulkan_rig_barrier(cmd_buffer)
	}
	return true
}
