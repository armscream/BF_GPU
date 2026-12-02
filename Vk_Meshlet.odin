// BF_GPU/Vk_Meshlet.odin
//
// Meshlet (task + mesh shader) graphics pipeline and per-frame recording.
//
// Built only when VK_EXT_mesh_shader is supported and BF_GPU_Mesh registered a
// Meshlet_Pipeline_Descriptor. The pipeline mirrors the traditional pipeline's
// bindless descriptor layout (set 0 = frame, set 1 = persistent/bindless, set 2 =
// per-pass Hi-Z depth pyramid) and push constant block, so traditional and
// meshlet geometry share a swapchain without rebinding most state.
//
// Buckets 0..3 are traditional, 4..7 meshlet (pipeline_offset = 1). Each meshlet
// bucket issues one vkCmdDrawMeshTasksIndirect whose groupCountX comes from the
// meshlet region of the global indirect command buffer (byte offset =
// traditionalCount * 20); groupCountX == 0 is a GPU-side no-op.
//
// vulkan_record_meshlet_passes runs after vulkan_record_traditional_passes. The
// traditional pass leaves depth in DEPTH_READ_ONLY_OPTIMAL, so this pass
// re-opens the shared colour + depth scope against DEPTH_ATTACHMENT_OPTIMAL.

package BF_GPU

import "core:log"
import "core:strings"
import vk "vendor:vulkan"

// State.

@(private)
VULKAN_MESHLET_STATE: Vulkan_Meshlet_State

Vulkan_Meshlet_State :: struct {
	// Shader handles (into VULKAN_SHADER_MAP) and pipeline handle (into
	// VULKAN_PIPELINE_MAP). We keep the shaders so shutdown can release them
	// even after the extension detaches.
	task_shader:     rawptr,
	mesh_shader:     rawptr,
	fragment_shader: rawptr,
	pipeline:        rawptr,
	max_meshlets_per_wg: u32,
	initialized:     bool,
}

// Inclusive range of meshlet bucket indices (PIPELINE_MESHLET == 1, four buckets).
ML_BUCKET_MESHLET_FIRST :: 4
ML_BUCKET_MESHLET_LAST  :: 7

// Stride of the meshlet region's VkDrawMeshTasksIndirectCommandEXT entries;
// matches VK_GLOBAL_MESHLET_CMD_STRIDE_BYTES in the shaders.
ML_INDIRECT_CMD_STRIDE_BYTES :: u32(12)

// Stride of the traditional region's VkDrawIndexedIndirectCommand entries;
// matches VK_GLOBAL_TRADITIONAL_CMD_STRIDE_BYTES.
ML_TRADITIONAL_CMD_STRIDE_BYTES :: u32(20)

// Init / shutdown.

// vulkan_meshlet_init compiles the task + mesh shaders from the BF_GPU_Mesh
// descriptor and builds the graphics pipeline. Returns false (meshlet pass
// permanently skipped) when mesh shaders are unsupported or no descriptor was
// registered.
vulkan_meshlet_init :: proc() -> bool {
	if VULKAN_MESHLET_STATE.initialized {
		log.warn("[BF_GPU/Vulkan] meshlet_init called twice; ignoring")
		return true
	}
	if VULKAN_STATE.device == nil {
		log.error("[BF_GPU/Vulkan] meshlet_init before Vulkan device creation")
		return false
	}
	if !VULKAN_STATE.mesh_shader_supported {
		log.info("[BF_GPU/Vulkan] mesh shaders not supported by physical device; meshlet pipeline disabled")
		return false
	}
	if !vulkan_descriptor_initialized() {
		log.error("[BF_GPU/Vulkan] meshlet_init before descriptor model init")
		return false
	}
	if VULKAN_STATE.swapchain.handle == {} {
		log.error("[BF_GPU/Vulkan] meshlet_init before swapchain exists")
		return false
	}

	// BF_GPU_Mesh is the only contributor; use the task/mesh shader paths it
	// hands us.
	descriptor_raw := meshlet_pipeline_descriptor_get()
	if descriptor_raw == nil {
		log.info("[BF_GPU/Vulkan] meshlet descriptor not registered; meshlet pipeline disabled")
		return false
	}
	descriptor := cast(^Meshlet_Pipeline_Descriptor)descriptor_raw
	if descriptor.task_shader == nil || descriptor.mesh_shader == nil {
		log.warn("[BF_GPU/Vulkan] meshlet descriptor missing task/mesh shader paths")
		return false
	}

	if !vulkan_meshlet_build_pipeline(descriptor) {
		log.error("[BF_GPU/Vulkan] meshlet pipeline build failed")
		vulkan_meshlet_shutdown()
		return false
	}

	VULKAN_MESHLET_STATE.initialized = true
	log.info("[BF_GPU/Vulkan] meshlet (task + mesh) pipeline initialized")
	return true
}

// vulkan_meshlet_shutdown releases the meshlet pipeline + shader handles. Safe
// from a partial-init failure path and safe to call multiple times.
vulkan_meshlet_shutdown :: proc() {
	state := &VULKAN_MESHLET_STATE
	// A failed build may have left handles even though initialized is false;
	// release them so a re-init does not leak stale refcounts.
	if state.pipeline != nil do vulkan_backend_destroy_pipeline_impl(state.pipeline)
	if state.task_shader != nil do vulkan_backend_destroy_shader_impl(state.task_shader)
	if state.mesh_shader != nil do vulkan_backend_destroy_shader_impl(state.mesh_shader)
	if state.fragment_shader != nil do vulkan_backend_destroy_shader_impl(state.fragment_shader)
	state^ = {}
}

vulkan_meshlet_initialized :: proc() -> bool {
	return VULKAN_MESHLET_STATE.initialized
}

// Pipeline construction.

// vulkan_meshlet_build_pipeline compiles Traditional.frag plus the task + mesh
// shaders from the BF_GPU_Mesh descriptor and builds the meshlet pipeline
// against the bindless layouts the traditional pipeline uses.
vulkan_meshlet_build_pipeline :: proc(descriptor: ^Meshlet_Pipeline_Descriptor) -> bool {
	// No vertex_shader: vertex data flows through buffer device address SSBOs
	// the task/mesh pair consumes.
	fragment_path := strings.clone_to_cstring(
		"Passes/Shading/Traditional/Traditional.frag",
		context.temp_allocator,
	)
	task_path := strings.clone_to_cstring(string(descriptor.task_shader), context.temp_allocator)
	mesh_path := strings.clone_to_cstring(string(descriptor.mesh_shader), context.temp_allocator)

	frag := vulkan_backend_compile_shader_impl(fragment_path, "fragment")
	if frag == nil {
		log.error("[BF_GPU/Vulkan] meshlet: failed to compile Traditional.frag")
		return false
	}
	task := vulkan_backend_compile_shader_impl(task_path, "task")
	if task == nil {
		log.error("[BF_GPU/Vulkan] meshlet: failed to compile task shader")
		vulkan_backend_destroy_shader_impl(frag)
		return false
	}
	mesh := vulkan_backend_compile_shader_impl(mesh_path, "mesh")
	if mesh == nil {
		log.error("[BF_GPU/Vulkan] meshlet: failed to compile mesh shader")
		vulkan_backend_destroy_shader_impl(task)
		vulkan_backend_destroy_shader_impl(frag)
		return false
	}

	// PC_Traditional_Meshlet_Pass is reused by Meshlet.task / Meshlet.mesh; the
	// byte size must match TR_PC_BYTE_SIZE the traditional pass uses.
	push_constant_size := TR_PC_BYTE_SIZE

	swapchain_format := VULKAN_STATE.swapchain.format
	depth_format := vulkan_traditional_depth_format()

	pipeline_desc := Graphics_Pipeline_Description {
		name                   = "BF_GPU.Meshlet",
		vertex_shader          = nil,
		fragment_shader        = frag,
		task_shader            = task,
		mesh_shader            = mesh,
		push_constant_size     = push_constant_size,
		descriptor_set_layouts = vulkan_descriptor_pipeline_layouts(),
		color_formats       = []vk.Format{swapchain_format},
		depth_format        = depth_format,
		depth_test          = true,
		depth_write         = true,
		cull_mode           = {},
		front_face          = .CLOCKWISE,
		samples             = 1,
		blend_enable        = true,
	}

	pipeline := vulkan_create_graphics_pipeline(&pipeline_desc)
	if pipeline == nil {
		log.error("[BF_GPU/Vulkan] meshlet: vkCreateGraphicsPipelines failed")
		vulkan_backend_destroy_shader_impl(task)
		vulkan_backend_destroy_shader_impl(mesh)
		vulkan_backend_destroy_shader_impl(frag)
		return false
	}

	VULKAN_MESHLET_STATE.task_shader      = task
	VULKAN_MESHLET_STATE.mesh_shader      = mesh
	VULKAN_MESHLET_STATE.fragment_shader  = frag
	VULKAN_MESHLET_STATE.pipeline         = pipeline
	VULKAN_MESHLET_STATE.max_meshlets_per_wg = descriptor.max_meshlets_per_wg
	log.infof(
		"[BF_GPU/Vulkan] meshlet pipeline built (max_meshlets_per_wg=%d)",
		VULKAN_MESHLET_STATE.max_meshlets_per_wg,
	)
	return true
}

// vulkan_traditional_depth_format returns the D32_SFLOAT depth format the
// traditional pass uses; the meshlet pass reuses that attachment. UNDEFINED
// when the traditional state is not initialized.
vulkan_traditional_depth_format :: proc() -> vk.Format {
	if vulkan_traditional_initialized() {
		return VULKAN_TRADITIONAL_STATE.depth_format
	}
	return vk.Format.UNDEFINED
}

// Per-frame recording.

// vulkan_record_meshlet_passes emits the depth/swapchain transitions,
// dynamic rendering scope, descriptor bindings, push constants and the
// indirect-count meshlet draw. Ordering: re-open depth, transition swapchain,
// begin rendering, bind pipeline + sets + push, viewport + scissor, draw, end
// rendering, depth -> DEPTH_READ_ONLY_OPTIMAL, swapchain -> PRESENT_SRC_KHR.
//
// Returns false to abort the frame (skip submit/present).
vulkan_record_meshlet_passes :: proc(
	cmd_buffer: vk.CommandBuffer,
	frame: ^Vulkan_Frame,
	image_index: u32,
	frame_ctx: ^Frame_Context_State,
) -> bool {
	if !VULKAN_MESHLET_STATE.initialized do return true
	if cmd_buffer == {} || frame == nil || frame_ctx == nil do return false
	if VULKAN_MESHLET_STATE.pipeline == nil do return true
	if !vulkan_traditional_initialized() {
		return true // shared depth attachment does not exist yet
	}
	if VULKAN_TRADITIONAL_STATE.depth_image == {} ||
	   VULKAN_TRADITIONAL_STATE.depth_image_view == {} {
		return true
	}

	// 1. Depth+stencil: DEPTH_STENCIL_READ_ONLY_OPTIMAL ->
	// DEPTH_STENCIL_ATTACHMENT_OPTIMAL.
	vulkan_meshlet_transition_depth(cmd_buffer, .DEPTH_STENCIL_READ_ONLY_OPTIMAL, .DEPTH_STENCIL_ATTACHMENT_OPTIMAL)

	// 2. Swapchain -> COLOR_ATTACHMENT_OPTIMAL.
	vulkan_transition_swapchain_to_color_attachment(cmd_buffer, image_index)

	// 3. Dynamic rendering scope.
	color_attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = VULKAN_STATE.swapchain.image_views[image_index],
		imageLayout = .COLOR_ATTACHMENT_OPTIMAL,
		loadOp      = .LOAD,
		storeOp     = .STORE,
		clearValue  = vk.ClearValue{color = vk.ClearColorValue{float32 = [4]f32{0, 0, 0, 0}}},
	}
	depth_attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = VULKAN_TRADITIONAL_STATE.depth_image_view,
		imageLayout = .DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		loadOp      = .LOAD,
		storeOp     = .STORE,
		clearValue  = vk.ClearValue{depthStencil = vk.ClearDepthStencilValue{depth = 1.0, stencil = 0}},
	}
	// The shared depth format carries stencil, so the scope declares both
	// attachments. The meshlet pipeline does not access stencil; the load leaves
	// it untouched and the store discards it.
	stencil_attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = VULKAN_TRADITIONAL_STATE.depth_image_view,
		imageLayout = .DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		loadOp      = .LOAD,
		storeOp     = .DONT_CARE,
	}
	// Shares the traditional depth attachment + HDR colour target, so it must
	// cover the same internal render extent.
	render_extent := vulkan_traditional_render_extent()
	rendering_info := vk.RenderingInfo {
		sType                = .RENDERING_INFO,
		renderArea = vk.Rect2D {
			offset = vk.Offset2D{x = 0, y = 0},
			extent = render_extent,
		},
		layerCount           = 1,
		colorAttachmentCount = 1,
		pColorAttachments    = &color_attachment,
		pDepthAttachment     = &depth_attachment,
		pStencilAttachment   = &stencil_attachment,
	}
	vk.CmdBeginRendering(cmd_buffer, &rendering_info)

	// 4. Bind pipeline + push constants.
	pipeline, layout := vulkan_pipeline_vk(VULKAN_MESHLET_STATE.pipeline)
	if pipeline == {} || layout == {} {
		vk.CmdEndRendering(cmd_buffer)
		log.error("[BF_GPU/Vulkan] meshlet: pipeline or layout is nil")
		return false
	}
	vk.CmdBindPipeline(cmd_buffer, .GRAPHICS, pipeline)

	pc := PC_Traditional_Meshlet_Pass {
		frame_global_context_buffer_addr = frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		base_descriptor_offset            = 0,
		material_render_type              = 0,
		disable_cone_culling              = 0,
	}
	vk.CmdPushConstants(
		cmd_buffer,
		layout,
		{.TASK_EXT, .TASK_NV, .MESH_EXT, .MESH_NV, .FRAGMENT},
		0,
		TR_PC_BYTE_SIZE,
		cast([^]u8)&pc,
	)

	fid := int(VULKAN_STATE.frame_index)
	if fid < 0 || fid >= MAX_FRAMES_IN_FLIGHT {
		vk.CmdEndRendering(cmd_buffer)
		log.errorf("[BF_GPU/Vulkan] meshlet: invalid frame_index %d", fid)
		return false
	}
	vulkan_descriptor_bind_sets(cmd_buffer, .GRAPHICS, layout, 0, 3, fid)

	// Viewport + scissor.
	viewport := vk.Viewport {
		x        = 0.0,
		y        = 0.0,
		width    = cast(f32)render_extent.width,
		height   = cast(f32)render_extent.height,
		minDepth = 0.0,
		maxDepth = 1.0,
	}
	scissor := vk.Rect2D {
		offset = vk.Offset2D{x = 0, y = 0},
		extent = render_extent,
	}
	vk.CmdSetViewport(cmd_buffer, 0, 1, &viewport)
	vk.CmdSetScissor(cmd_buffer, 0, 1, &scissor)

	// One indirect-count draw covers all four meshlet buckets; the GPU reads
	// drawCount from .Global_Draw_Count, so the CPU never reads the count.
	indirect_buffer := vulkan_frame_buffer_vk(frame_ctx, .Global_Indirect_Command)
	if indirect_buffer == {} {
		// No geometry: skip the draws but leave the frame consistent.
		vk.CmdEndRendering(cmd_buffer)
		vulkan_meshlet_transition_depth(cmd_buffer, .DEPTH_STENCIL_ATTACHMENT_OPTIMAL, .DEPTH_STENCIL_READ_ONLY_OPTIMAL)
		vulkan_transition_swapchain_to_present(cmd_buffer, image_index)
		return true
	}

	if !indirect_count_record_meshlet(cmd_buffer, frame_ctx) {
		vk.CmdEndRendering(cmd_buffer)
		log.error("[BF_GPU/Vulkan] meshlet: indirect-count dispatch failed")
		return false
	}

	vk.CmdEndRendering(cmd_buffer)

	// Depth+stencil -> DEPTH_STENCIL_READ_ONLY_OPTIMAL so the next frame's culling
	// can sample it.
	vulkan_meshlet_transition_depth(cmd_buffer, .DEPTH_STENCIL_ATTACHMENT_OPTIMAL, .DEPTH_STENCIL_READ_ONLY_OPTIMAL)

	vulkan_transition_swapchain_to_present(cmd_buffer, image_index)

	return true
}

// vulkan_meshlet_transition_depth inserts a synchronization2 image memory
// barrier on the shared depth attachment. The meshlet pass re-opens the scope
// the traditional pass closed, so the in/out transitions differ from
// vulkan_traditional_transition_depth.
vulkan_meshlet_transition_depth :: proc(
	cmd_buffer: vk.CommandBuffer,
	old_layout, new_layout: vk.ImageLayout,
) {
	if VULKAN_TRADITIONAL_STATE.depth_image == {} do return

	src_stage: vk.PipelineStageFlags2 = {.EARLY_FRAGMENT_TESTS, .LATE_FRAGMENT_TESTS}
	src_access: vk.AccessFlags2 = {.DEPTH_STENCIL_ATTACHMENT_WRITE}
	dst_stage: vk.PipelineStageFlags2 = {.EARLY_FRAGMENT_TESTS, .LATE_FRAGMENT_TESTS}
	dst_access: vk.AccessFlags2 = {.DEPTH_STENCIL_ATTACHMENT_WRITE}

	#partial switch new_layout {
	case .DEPTH_STENCIL_READ_ONLY_OPTIMAL:
		dst_stage = {.FRAGMENT_SHADER, .COMPUTE_SHADER}
		dst_access = {.DEPTH_STENCIL_ATTACHMENT_READ, .SHADER_READ}
	}
	#partial switch old_layout {
	case .DEPTH_STENCIL_READ_ONLY_OPTIMAL:
		src_stage = {.FRAGMENT_SHADER, .COMPUTE_SHADER}
		src_access = {.DEPTH_STENCIL_ATTACHMENT_READ, .SHADER_READ}
	}

	vulkan_image_barrier(
		cmd_buffer,
		VULKAN_TRADITIONAL_STATE.depth_image,
		src_stage,
		src_access,
		dst_stage,
		dst_access,
		old_layout,
		new_layout,
		{.DEPTH, .STENCIL},
	)
}
