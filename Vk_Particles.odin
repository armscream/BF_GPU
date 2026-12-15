// BF_GPU/Vk_Particles.odin
//
// GPU particle pipelines. The simulation is a two-dispatch compute pass
// (bucket reset, then one workgroup per emitter) that appends compacted
// billboards to two indirect draws. The draw pipelines only read the instance
// buffer through the frame context, so they need no material descriptors.

package BF_GPU

import "core:log"
import vk "vendor:vulkan"

PC_Particle_Draw :: struct {
	frame_global_context_buffer_addr: u64,
	bucket:                           u32,
	_pad:                             u32,
}

#assert(size_of(PC_Particle_Draw) == 16)

@(private)
Vulkan_Particle_State :: struct {
	initialized: bool,
	pipeline_sim:     rawptr,
	pipeline_reset:   rawptr,
	pipeline_additive: rawptr,
	pipeline_alpha:   rawptr,
	shader_sim:       rawptr,
	shader_reset:     rawptr,
	shader_vert:      rawptr,
	shader_frag:      rawptr,
}

@(private)
VULKAN_PARTICLES: Vulkan_Particle_State

vulkan_particles_initialized :: #force_inline proc() -> bool {
	return VULKAN_PARTICLES.initialized
}

vulkan_particles_enabled :: #force_inline proc() -> bool {
	return VULKAN_PARTICLES.initialized && BF_GPU_STATE.module.settings.particles_enabled
}

vulkan_particles_init :: proc() -> bool {
	st := &VULKAN_PARTICLES
	if st.initialized do return true

	compile := proc(path, stage: cstring) -> rawptr {
		return vulkan_backend_compile_shader_impl(path, stage)
	}
	st.shader_reset = compile(
		cstring_source("Passes/Particle/Reset.comp"),
		cstring_source("compute"),
	)
	st.shader_sim = compile(
		cstring_source("Passes/Particle/Simulate.comp"),
		cstring_source("compute"),
	)
	st.shader_vert = compile(
		cstring_source("Passes/Particle/Particle.vert"),
		cstring_source("vertex"),
	)
	st.shader_frag = compile(
		cstring_source("Passes/Particle/Particle.frag"),
		cstring_source("fragment"),
	)
	if st.shader_reset == nil || st.shader_sim == nil || st.shader_vert == nil || st.shader_frag == nil {
		log.error("[BF_GPU/Vulkan] particles: shader compile failed")
		vulkan_particles_shutdown()
		return false
	}

	compute_layouts := []vk.DescriptorSetLayout{}
	reset_desc := Compute_Pipeline_Description {
		name                   = "BF_GPU.Particle.Reset",
		compute_shader         = st.shader_reset,
		push_constant_size     = u32(size_of(PC_Frame_Context_Only)),
		descriptor_set_layouts = compute_layouts,
	}
	st.pipeline_reset = vulkan_create_compute_pipeline(&reset_desc)
	if st.pipeline_reset == nil {
		log.error("[BF_GPU/Vulkan] particles: reset pipeline failed")
		vulkan_particles_shutdown()
		return false
	}

	sim_desc := reset_desc
	sim_desc.name = "BF_GPU.Particle.Simulate"
	sim_desc.compute_shader = st.shader_sim
	st.pipeline_sim = vulkan_create_compute_pipeline(&sim_desc)
	if st.pipeline_sim == nil {
		log.error("[BF_GPU/Vulkan] particles: simulation pipeline failed")
		vulkan_particles_shutdown()
		return false
	}

	hdr_format := BF_GPU_STATE.vulkan.post_chain.hdr.format
	if hdr_format == .UNDEFINED {
		log.error("[BF_GPU/Vulkan] particles: HDR target unavailable")
		vulkan_particles_shutdown()
		return false
	}
	draw_common := Graphics_Pipeline_Description {
		vertex_shader          = st.shader_vert,
		fragment_shader        = st.shader_frag,
		push_constant_size     = u32(size_of(PC_Particle_Draw)),
		descriptor_set_layouts = vulkan_descriptor_pipeline_layouts(),
		depth_format           = VULKAN_TRADITIONAL_STATE.depth_format,
		depth_test             = true,
		depth_write            = false,
		cull_mode              = {},
		front_face             = .CLOCKWISE,
		samples                = 1,
		blend_enable           = true,
	}
	formats := [1]vk.Format{hdr_format}
	draw_common.color_formats = formats[:]

	additive_desc := draw_common
	additive_desc.name = "BF_GPU.Particle.Additive"
	additive_desc.blend_additive = true
	st.pipeline_additive = vulkan_create_graphics_pipeline(&additive_desc)
	if st.pipeline_additive == nil {
		log.error("[BF_GPU/Vulkan] particles: additive pipeline failed")
		vulkan_particles_shutdown()
		return false
	}

	alpha_desc := draw_common
	alpha_desc.name = "BF_GPU.Particle.Alpha"
	st.pipeline_alpha = vulkan_create_graphics_pipeline(&alpha_desc)
	if st.pipeline_alpha == nil {
		log.error("[BF_GPU/Vulkan] particles: alpha pipeline failed")
		vulkan_particles_shutdown()
		return false
	}

	st.initialized = true
	return true
}

vulkan_particles_shutdown :: proc() {
	st := &VULKAN_PARTICLES
	for p in ([]rawptr{st.pipeline_sim, st.pipeline_reset, st.pipeline_additive, st.pipeline_alpha}) {
		if p != nil do vulkan_backend_destroy_pipeline_impl(p)
	}
	for s in ([]rawptr{st.shader_sim, st.shader_reset, st.shader_vert, st.shader_frag}) {
		if s != nil do vulkan_backend_destroy_shader_impl(s)
	}
	st^ = {}
}

@(private)
vulkan_particles_compute_barrier :: proc(cmd: vk.CommandBuffer) {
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
	vk.CmdPipelineBarrier2(cmd, &dep)
}

vulkan_particles_record_sim :: proc(cmd: vk.CommandBuffer, frame_ctx: ^Frame_Context_State) -> bool {
	st := &VULKAN_PARTICLES
	if !vulkan_particles_enabled() do return true
	if cmd == {} || frame_ctx == nil do return false
	emitter_count := frame_ctx.frame_ctx.particle_emitter_count
	if emitter_count == 0 do return true

	frame_addr := frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr
	pc := PC_Frame_Context_Only{frame_global_context_buffer_addr = frame_addr}

	reset_pipeline, reset_layout := vulkan_pipeline_vk(st.pipeline_reset)
	if reset_pipeline == {} || reset_layout == {} do return false
	vk.CmdBindPipeline(cmd, .COMPUTE, reset_pipeline)
	vk.CmdPushConstants(cmd, reset_layout, {.COMPUTE}, 0, u32(size_of(PC_Frame_Context_Only)), transmute([^]u8)&pc)
	vk.CmdDispatch(cmd, 1, 1, 1)

	vulkan_particles_compute_barrier(cmd)

	sim_pipeline, sim_layout := vulkan_pipeline_vk(st.pipeline_sim)
	if sim_pipeline == {} || sim_layout == {} do return false
	vk.CmdBindPipeline(cmd, .COMPUTE, sim_pipeline)
	vk.CmdPushConstants(cmd, sim_layout, {.COMPUTE}, 0, u32(size_of(PC_Frame_Context_Only)), transmute([^]u8)&pc)
	vk.CmdDispatch(cmd, emitter_count, 1, 1)
	return true
}

@(private)
vulkan_particles_draw_bucket :: proc(
	cmd: vk.CommandBuffer,
	pipeline: rawptr,
	indirect: vk.Buffer,
	frame_addr: u64,
	bucket: u32,
	fid: int,
) {
	vk_pipeline, layout := vulkan_pipeline_vk(pipeline)
	if vk_pipeline == {} || layout == {} || indirect == {} do return

	vk.CmdBindPipeline(cmd, .GRAPHICS, vk_pipeline)
	vulkan_descriptor_bind_sets(cmd, .GRAPHICS, layout, 0, 3, fid)
	pc := PC_Particle_Draw{frame_global_context_buffer_addr = frame_addr, bucket = bucket}
	vk.CmdPushConstants(cmd, layout, {.VERTEX, .FRAGMENT}, 0, u32(size_of(PC_Particle_Draw)), transmute([^]u8)&pc)
	vk.CmdDrawIndirect(
		cmd,
		indirect,
		vk.DeviceSize(bucket) * vk.DeviceSize(size_of(Gpu_Particle_Draw_Command)),
		1,
		u32(size_of(Gpu_Particle_Draw_Command)),
	)
}

// vulkan_particles_record_draw issues the two bucket draws inside the
// traditional HDR scope, after the transparent bucket.
vulkan_particles_record_draw :: proc(cmd: vk.CommandBuffer, frame_ctx: ^Frame_Context_State) {
	st := &VULKAN_PARTICLES
	if !vulkan_particles_enabled() do return
	if cmd == {} || frame_ctx == nil do return
	if frame_ctx.frame_ctx.particle_emitter_count == 0 do return
	if vulkan_traditional_msaa_active() do return

	indirect_entry := frame_ctx.buffers[Gpu_Buffer_Kind.Particle_Indirect]
	vk_entry, ok := VULKAN_BUFFER_MAP[indirect_entry.handle]
	if !ok || vk_entry == nil || vk_entry.buffer == {} do return

	frame_addr := frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr
	fid := int(BF_GPU_STATE.vulkan.frame_index)
	if fid < 0 || fid >= MAX_FRAMES_IN_FLIGHT do return

	vulkan_particles_draw_bucket(
		cmd, st.pipeline_additive, vk_entry.buffer, frame_addr, PARTICLE_BUCKET_ADDITIVE, fid,
	)
	vulkan_particles_draw_bucket(
		cmd, st.pipeline_alpha, vk_entry.buffer, frame_addr, PARTICLE_BUCKET_ALPHA, fid,
	)
}
