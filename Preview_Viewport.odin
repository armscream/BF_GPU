// Engine/src/Modules/BF_GPU/Preview_Viewport.odin
//
// Offscreen preview viewport provider (section 3.8 of Plans/nodegraphplan.md).
// A viewport owns an independent render target (colour + depth), a preview
// actor and its own orbit camera. Each frame the render thread prepares the
// dirty target, evaluates the actor's palette and draws it into the target;
// the UI overlay then samples the target through the append-only external
// texture mapping. No CPU readback or swapchain state is involved.

package BF_GPU

import "base:runtime"
import "core:log"
import "core:math"
import "core:strings"
import vk "vendor:vulkan"

import CoreEditor "../../Core/Editor"
import mth "../../Core/BF_Math"

PREVIEW_VIEWPORT_MAX_DIMENSION :: u32(2048)

Preview_Viewport :: struct {
	handle:         CoreEditor.Preview_Viewport_Handle,
	allocator:      runtime.Allocator,
	alive:          bool,

	actor:          CoreEditor.Preview_Actor_Handle,
	width:          u32,
	height:         u32,
	visible:        bool,
	clear_colour:   [4]f32,
	camera:         CoreEditor.Preview_Viewport_Camera,
	texture_id:     u32,
	external_bound: bool,
	external_width: u32,
	external_height: u32,

	// Render-thread target resources. target_dirty forces a recreate; the
	// revision changes whenever the view is recreated so the UI overlay
	// refreshes its descriptor set.
	target_dirty:   bool,
	target_ready:   bool,
	color_image:    Vulkan_Image,
	color_view:     vk.ImageView,
	depth_image:    Vulkan_Image,
	depth_view:     vk.ImageView,
	color_ready:    bool,
	depth_ready:    bool,
	revision:       u64,
}

Preview_Push_Constants :: struct {
	view_proj:    [16]f32,
	palette_addr: u64,
}

// Matches PushConstants in Preview.vert: mat4 + buffer reference (8 bytes).
#assert(size_of(Preview_Push_Constants) == 72)

Preview_Render_State :: struct {
	pipeline:     rawptr,
	vert_shader:  rawptr,
	frag_shader:  rawptr,
	attempted:    bool,
	initialized:  bool,
}

@(private)
PREVIEW_RENDER: Preview_Render_State

// --- state helpers ---------------------------------------------------------

@(private)
preview_viewport_find_unlocked :: proc(handle: CoreEditor.Preview_Viewport_Handle) -> ^Preview_Viewport {
	if handle == CoreEditor.PREVIEW_VIEWPORT_HANDLE_INVALID do return nil
	for vp in PREVIEW_STATE.viewports {
		if vp != nil && vp.alive && vp.handle == handle do return vp
	}
	return nil
}

@(private)
preview_viewport_find_texture_unlocked :: proc(id: u32) -> ^Preview_Viewport {
	if id == 0 do return nil
	for vp in PREVIEW_STATE.viewports {
		if vp != nil && vp.alive && vp.texture_id == id do return vp
	}
	return nil
}

// --- camera helpers --------------------------------------------------------

@(private)
preview_normalize_or :: proc(v: mth.Vec3, fallback: mth.Vec3) -> mth.Vec3 {
	l := mth.vec3_len(v)
	if l <= 1e-6 do return fallback
	return mth.Vec3{v.x / l, v.y / l, v.z / l}
}

@(private)
preview_camera_sanitize :: proc(cam: CoreEditor.Preview_Viewport_Camera) -> CoreEditor.Preview_Viewport_Camera {
	out := cam
	if out.position == ([3]f32{}) && out.target == ([3]f32{}) {
		out.position = {0, 1.5, 4}
		out.target = {0, 1, 0}
	}
	if out.up == ([3]f32{}) do out.up = {0, 1, 0}
	if out.fov_degrees <= 0 do out.fov_degrees = 45
	if out.near_plane <= 0 do out.near_plane = 0.1
	if out.far_plane <= out.near_plane do out.far_plane = out.near_plane + 1000
	return out
}

@(private)
preview_viewport_view_proj :: proc(vp: ^Preview_Viewport) -> [16]f32 {
	pos := mth.Vec3{vp.camera.position[0], vp.camera.position[1], vp.camera.position[2]}
	target := mth.Vec3{vp.camera.target[0], vp.camera.target[1], vp.camera.target[2]}
	up := mth.Vec3{vp.camera.up[0], vp.camera.up[1], vp.camera.up[2]}
	if up == (mth.Vec3{}) do up = {0, 1, 0}
	forward := preview_normalize_or(mth.vec3_sub(target, pos), {0, 0, -1})
	right := preview_normalize_or(mth.vec3_cross(forward, up), {1, 0, 0})
	true_up := mth.vec3_cross(right, forward)
	world := mth.Mat4 {
		right.x, right.y, right.z, 0,
		true_up.x, true_up.y, true_up.z, 0,
		-forward.x, -forward.y, -forward.z, 0,
		pos.x, pos.y, pos.z, 1,
	}
	view, inv_ok := mat4_affine_inverse(world)
	if !inv_ok do view = mth.MAT4_IDENTITY
	aspect := f32(vp.width) / f32(max(vp.height, 1))
	fov_rad := vp.camera.fov_degrees * f32(math.PI / 180.0)
	projection := mat4_y_flip(mat4_perspective(fov_rad, aspect, vp.camera.near_plane, vp.camera.far_plane))
	vp16 := mat4_mul(projection, view)
	return vp16
}

// --- target lifecycle (render thread) --------------------------------------

@(private)
preview_viewport_destroy_target :: proc(vp: ^Preview_Viewport) {
	if vp == nil do return
	device := BF_GPU_STATE.vulkan.device
	if vp.color_view != {} && device != nil do vk.DestroyImageView(device, vp.color_view, nil)
	if vp.depth_view != {} && device != nil do vk.DestroyImageView(device, vp.depth_view, nil)
	vp.color_view = {}
	vp.depth_view = {}
	if vp.color_image.image != {} do vulkan_destroy_image_now(&vp.color_image)
	if vp.depth_image.image != {} do vulkan_destroy_image_now(&vp.depth_image)
	vp.target_ready = false
	vp.color_ready = false
	vp.depth_ready = false
}

@(private)
preview_viewport_create_target :: proc(vp: ^Preview_Viewport) -> bool {
	if vp == nil || BF_GPU_STATE.vulkan.device == nil do return false
	width := clamp(vp.width, 1, PREVIEW_VIEWPORT_MAX_DIMENSION)
	height := clamp(vp.height, 1, PREVIEW_VIEWPORT_MAX_DIMENSION)
	if width != vp.width || height != vp.height {
		vp.width = width
		vp.height = height
	}
	extent := Image_Extent_2D{width = width, height = height}

	color_desc := image_description_default(
		.R8G8B8A8_Unorm,
		extent,
		{.Color_Attachment, .Sampled},
	)
	color_desc.name = "Preview.Color"
	color_image, color_ok := vulkan_create_image(color_desc)
	if !color_ok {
		log.warn("[BF_GPU] preview viewport: colour image creation failed")
		return false
	}
	color_view_desc := image_view_description_default(Gpu_Image_Handle(1), .View_2D, .R8G8B8A8_Unorm)
	color_view, color_view_ok := vulkan_create_image_view_for_image(&color_image, color_view_desc)
	if !color_view_ok {
		vulkan_destroy_image_now(&color_image)
		return false
	}

	depth_desc := image_description_default(
		.D24_Unorm_S8_Uint,
		extent,
		{.Depth_Stencil_Attachment},
	)
	depth_desc.name = "Preview.Depth"
	depth_image, depth_ok := vulkan_create_image(depth_desc)
	if !depth_ok {
		vk.DestroyImageView(BF_GPU_STATE.vulkan.device, color_view, nil)
		vulkan_destroy_image_now(&color_image)
		return false
	}
	depth_view_desc := image_view_description_default(Gpu_Image_Handle(1), .View_2D, .D24_Unorm_S8_Uint)
	depth_view, depth_view_ok := vulkan_create_image_view_for_image(&depth_image, depth_view_desc)
	if !depth_view_ok {
		vulkan_destroy_image_now(&depth_image)
		vk.DestroyImageView(BF_GPU_STATE.vulkan.device, color_view, nil)
		vulkan_destroy_image_now(&color_image)
		return false
	}

	vp.color_image = color_image
	vp.color_view = color_view
	vp.depth_image = depth_image
	vp.depth_view = depth_view
	vp.target_ready = true
	vp.color_ready = false
	vp.depth_ready = false
	vp.target_dirty = false
	vp.revision += 1
	return true
}

// --- pipeline --------------------------------------------------------------

@(private)
preview_render_ensure_pipeline :: proc() -> bool {
	state := &PREVIEW_RENDER
	if state.initialized do return true
	if state.attempted do return false
	if BF_GPU_STATE.vulkan.device == nil do return false
	state.attempted = true

	vert := vulkan_backend_compile_shader_impl(
		strings.clone_to_cstring("Passes/Preview/Preview.vert", context.temp_allocator),
		strings.clone_to_cstring("vertex", context.temp_allocator),
	)
	if vert == nil {
		log.warn("[BF_GPU] preview: Preview.vert compile failed")
		return false
	}
	frag := vulkan_backend_compile_shader_impl(
		strings.clone_to_cstring("Passes/Preview/Preview.frag", context.temp_allocator),
		strings.clone_to_cstring("fragment", context.temp_allocator),
	)
	if frag == nil {
		log.warn("[BF_GPU] preview: Preview.frag compile failed")
		vulkan_backend_destroy_shader_impl(vert)
		return false
	}

	bindings := [1]vk.VertexInputBindingDescription {
		{
			binding   = 0,
			stride    = u32(size_of(Preview_Skin_Vertex)),
			inputRate = .VERTEX,
		},
	}
	attributes := [4]vk.VertexInputAttributeDescription {
		{
			location = 0,
			binding  = 0,
			format   = .R32G32B32_SFLOAT,
			offset   = u32(offset_of(Preview_Skin_Vertex, pos)),
		},
		{
			location = 1,
			binding  = 0,
			format   = .R32G32B32_SFLOAT,
			offset   = u32(offset_of(Preview_Skin_Vertex, normal)),
		},
		{
			location = 2,
			binding  = 0,
			format   = .R32G32B32A32_SFLOAT,
			offset   = u32(offset_of(Preview_Skin_Vertex, joints)),
		},
		{
			location = 3,
			binding  = 0,
			format   = .R32G32B32A32_SFLOAT,
			offset   = u32(offset_of(Preview_Skin_Vertex, weights)),
		},
	}
	formats := [1]vk.Format {image_format_to_vk(.R8G8B8A8_Unorm)}
	depth_format := image_format_to_vk(.D24_Unorm_S8_Uint)
	desc := Graphics_Pipeline_Description {
		name                   = "BF_GPU.Preview",
		vertex_shader          = vert,
		fragment_shader        = frag,
		push_constant_size     = u32(size_of(u64)), // scratch param pointer
		descriptor_set_layouts = nil,
		color_formats          = formats[:],
		depth_format           = depth_format,
		depth_test             = true,
		depth_write            = true,
		cull_mode              = {},
		front_face             = .CLOCKWISE,
		samples                = 1,
		vertex_bindings        = bindings[:],
		vertex_attributes      = attributes[:],
		uses_classic_sets      = true,
	}
	pipeline := vulkan_create_graphics_pipeline(&desc)
	if pipeline == nil {
		log.warn("[BF_GPU] preview: pipeline build failed")
		vulkan_backend_destroy_shader_impl(frag)
		vulkan_backend_destroy_shader_impl(vert)
		return false
	}
	state.pipeline = pipeline
	state.vert_shader = vert
	state.frag_shader = frag
	state.initialized = true
	log.info("[BF_GPU] preview viewport pipeline initialized")
	return true
}

// --- frame preparation / recording (render thread) -------------------------

preview_render_prepare_frame :: proc() {
	if !BF_GPU_STATE.vulkan.initialized || BF_GPU_STATE.vulkan.device == nil do return

	preview_state_lock()
	defer preview_state_unlock()

	need_idle := len(PREVIEW_STATE.retired_gpu) > 0 || len(PREVIEW_STATE.retired_viewports) > 0
	if !need_idle {
		for vp in PREVIEW_STATE.viewports {
			if vp == nil || !vp.alive do continue
			if !vp.visible && vp.target_ready {
				need_idle = true
				break
			}
			if vp.visible && vp.target_ready && (vp.target_dirty || vp.width == 0 || vp.height == 0) {
				need_idle = true
				break
			}
		}
	}
	if need_idle {
		_ = vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)
	}

	for len(PREVIEW_STATE.retired_gpu) > 0 {
		actor := pop(&PREVIEW_STATE.retired_gpu)
		if actor == nil do continue
		preview_actor_destroy_gpu(actor)
		preview_actor_free_assets(actor)
		if len(actor.model_source) > 0 do delete(actor.model_source, actor.allocator)
		if len(actor.skeleton_source) > 0 do delete(actor.skeleton_source, actor.allocator)
		free(actor, actor.allocator)
	}
	for len(PREVIEW_STATE.retired_viewports) > 0 {
		vp := pop(&PREVIEW_STATE.retired_viewports)
		if vp == nil do continue
		preview_viewport_destroy_target(vp)
		if vp.external_bound {
			gpu_ui_external_unbind(vp.texture_id)
			vp.external_bound = false
		}
		free(vp, vp.allocator)
	}

	any_visible := false
	for vp in PREVIEW_STATE.viewports {
		if vp == nil || !vp.alive do continue
		if !vp.visible {
			if vp.target_ready do preview_viewport_destroy_target(vp)
			if vp.external_bound {
				gpu_ui_external_unbind(vp.texture_id)
				vp.external_bound = false
			}
			continue
		}
		any_visible = true
		if !vp.external_bound || vp.external_width != vp.width || vp.external_height != vp.height {
			if gpu_ui_external_bind(vp.texture_id, i32(vp.width), i32(vp.height)) {
				vp.external_bound = true
				vp.external_width = vp.width
				vp.external_height = vp.height
			}
		}
		if vp.target_dirty || !vp.target_ready {
			if vp.target_ready do preview_viewport_destroy_target(vp)
			if !preview_viewport_create_target(vp) do continue
		}
		actor := preview_actor_find_unlocked(vp.actor)
		if actor != nil && actor.alive && actor.visible {
			if preview_actor_sync_gpu(actor) {
				_ = preview_actor_eval_palette(actor)
			}
		}
	}
	if any_visible do _ = preview_render_ensure_pipeline()
}

preview_render_record :: proc(cmd: vk.CommandBuffer) -> bool {
	if !BF_GPU_STATE.vulkan.initialized || cmd == {} do return true
	state := &PREVIEW_RENDER
	if !state.initialized || state.pipeline == nil do return true
	pipeline := cast(^Vulkan_Pipeline)state.pipeline
	if pipeline.pipeline == {} || pipeline.layout == {} do return true

	preview_state_lock()
	defer preview_state_unlock()

	for vp in PREVIEW_STATE.viewports {
		if vp == nil || !vp.alive || !vp.visible || !vp.target_ready do continue
		if vp.color_view == {} || vp.depth_view == {} do continue

		color_old: vk.ImageLayout = vp.color_ready ? .SHADER_READ_ONLY_OPTIMAL : .UNDEFINED
		vulkan_image_barrier(
			cmd,
			vp.color_image.image,
			{.FRAGMENT_SHADER},
			{.SHADER_READ},
			{.COLOR_ATTACHMENT_OUTPUT},
			{.COLOR_ATTACHMENT_READ, .COLOR_ATTACHMENT_WRITE},
			color_old,
			.COLOR_ATTACHMENT_OPTIMAL,
			{.COLOR},
		)
		depth_old: vk.ImageLayout = vp.depth_ready ? .DEPTH_STENCIL_ATTACHMENT_OPTIMAL : .UNDEFINED
		vulkan_image_barrier(
			cmd,
			vp.depth_image.image,
			{.EARLY_FRAGMENT_TESTS, .LATE_FRAGMENT_TESTS},
			{.DEPTH_STENCIL_ATTACHMENT_READ, .DEPTH_STENCIL_ATTACHMENT_WRITE},
			{.EARLY_FRAGMENT_TESTS, .LATE_FRAGMENT_TESTS},
			{.DEPTH_STENCIL_ATTACHMENT_READ, .DEPTH_STENCIL_ATTACHMENT_WRITE},
			depth_old,
			.DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
			{.DEPTH, .STENCIL},
		)

		clear := vp.clear_colour
		color_attachment := vk.RenderingAttachmentInfo {
			sType       = .RENDERING_ATTACHMENT_INFO,
			imageView   = vp.color_view,
			imageLayout = .COLOR_ATTACHMENT_OPTIMAL,
			loadOp      = .CLEAR,
			storeOp     = .STORE,
			clearValue  = vk.ClearValue{color = vk.ClearColorValue{float32 = clear}},
		}
		depth_attachment := vk.RenderingAttachmentInfo {
			sType       = .RENDERING_ATTACHMENT_INFO,
			imageView   = vp.depth_view,
			imageLayout = .DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
			loadOp      = .CLEAR,
			storeOp     = .DONT_CARE,
			clearValue  = vk.ClearValue{depthStencil = vk.ClearDepthStencilValue{depth = 1.0, stencil = 0}},
		}
		rendering := vk.RenderingInfo {
			sType                = .RENDERING_INFO,
			renderArea           = vk.Rect2D{extent = {width = vp.width, height = vp.height}},
			layerCount           = 1,
			colorAttachmentCount = 1,
			pColorAttachments    = &color_attachment,
			pDepthAttachment     = &depth_attachment,
			pStencilAttachment   = &depth_attachment,
		}
		vk.CmdBeginRendering(cmd, &rendering)

		viewport := vk.Viewport {
			x        = 0,
			y        = 0,
			width    = f32(vp.width),
			height   = f32(vp.height),
			minDepth = 0,
			maxDepth = 1,
		}
		scissor := vk.Rect2D{extent = {width = vp.width, height = vp.height}}
		vk.CmdSetViewport(cmd, 0, 1, &viewport)
		vk.CmdSetScissor(cmd, 0, 1, &scissor)

		actor := preview_actor_find_unlocked(vp.actor)
		if actor != nil && actor.alive && actor.visible && actor.ready &&
		   actor.vertex_buffer.buffer != {} && actor.index_buffer.buffer != {} &&
		   actor.index_count > 0 && actor.palette_buffer.device_address != 0 {
			vulkan_cmd_bind_graphics(cmd, pipeline.pipeline)
			pc := Preview_Push_Constants {
				view_proj    = preview_viewport_view_proj(vp),
				palette_addr = u64(actor.palette_buffer.device_address),
			}
			if vulkan_push_scratch_params(cmd, pipeline.layout, {.VERTEX}, &pc, size_of(pc)) {
				offsets := [1]vk.DeviceSize{0}
				buffers := [1]vk.Buffer{actor.vertex_buffer.buffer}
				vk.CmdBindVertexBuffers(cmd, 0, 1, &buffers[0], &offsets[0])
				vk.CmdBindIndexBuffer(cmd, actor.index_buffer.buffer, 0, .UINT32)
				vk.CmdDrawIndexed(cmd, actor.index_count, 1, 0, 0, 0)
			}
		}

		vk.CmdEndRendering(cmd)

		vulkan_image_barrier(
			cmd,
			vp.color_image.image,
			{.COLOR_ATTACHMENT_OUTPUT},
			{.COLOR_ATTACHMENT_WRITE},
			{.FRAGMENT_SHADER},
			{.SHADER_READ},
			.COLOR_ATTACHMENT_OPTIMAL,
			.SHADER_READ_ONLY_OPTIMAL,
			{.COLOR},
		)
		vp.color_ready = true
		vp.depth_ready = true
	}
	return true
}

preview_render_shutdown :: proc() {
	state := &PREVIEW_RENDER
	if state.pipeline != nil do vulkan_backend_destroy_pipeline_impl(state.pipeline)
	if state.frag_shader != nil do vulkan_backend_destroy_shader_impl(state.frag_shader)
	if state.vert_shader != nil do vulkan_backend_destroy_shader_impl(state.vert_shader)
	state^ = {}

	if BF_GPU_STATE.vulkan.device == nil do return
	preview_state_lock()
	defer preview_state_unlock()
	if len(PREVIEW_STATE.viewports) > 0 || len(PREVIEW_STATE.actors) > 0 ||
	   len(PREVIEW_STATE.retired_gpu) > 0 || len(PREVIEW_STATE.retired_viewports) > 0 {
		_ = vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)
	}
	for vp in PREVIEW_STATE.viewports {
		if vp == nil do continue
		if vp.target_ready do preview_viewport_destroy_target(vp)
		if vp.external_bound {
			gpu_ui_external_unbind(vp.texture_id)
			vp.external_bound = false
		}
		vp.target_dirty = true
	}
	for len(PREVIEW_STATE.retired_gpu) > 0 {
		actor := pop(&PREVIEW_STATE.retired_gpu)
		if actor == nil do continue
		preview_actor_destroy_gpu(actor)
		preview_actor_free_assets(actor)
		if len(actor.model_source) > 0 do delete(actor.model_source, actor.allocator)
		if len(actor.skeleton_source) > 0 do delete(actor.skeleton_source, actor.allocator)
		free(actor, actor.allocator)
	}
	for len(PREVIEW_STATE.retired_viewports) > 0 {
		vp := pop(&PREVIEW_STATE.retired_viewports)
		if vp == nil do continue
		preview_viewport_destroy_target(vp)
		free(vp, vp.allocator)
	}
	for actor in PREVIEW_STATE.actors {
		if actor != nil do preview_actor_destroy_gpu(actor)
	}
}

// preview_ui_texture_target is the bridge the UI overlay calls for external
// texture ids: it returns the rendered image view and the revision that changes
// when the view is recreated.
preview_ui_texture_target :: proc(id: u32) -> (view: vk.ImageView, revision: u64, ok: bool) {
	preview_state_lock()
	defer preview_state_unlock()
	vp := preview_viewport_find_texture_unlocked(id)
	if vp == nil || !vp.target_ready || vp.color_view == {} do return {}, 0, false
	return vp.color_view, vp.revision, true
}

// --- service provider ------------------------------------------------------

@(private)
preview_viewport_service_create :: proc(
	instance: rawptr,
	desc: ^CoreEditor.Preview_Viewport_Desc,
) -> CoreEditor.Preview_Viewport_Handle {
	_ = instance
	if desc == nil do return CoreEditor.PREVIEW_VIEWPORT_HANDLE_INVALID
	preview_state_lock()
	defer preview_state_unlock()
	if len(PREVIEW_STATE.viewports) >= CoreEditor.PREVIEW_VIEWPORT_MAX {
		return CoreEditor.PREVIEW_VIEWPORT_HANDLE_INVALID
	}
	a := PREVIEW_STATE.allocator
	vp := new(Preview_Viewport, a)
	if vp == nil do return CoreEditor.PREVIEW_VIEWPORT_HANDLE_INVALID

	PREVIEW_STATE.next_viewport += 1
	PREVIEW_STATE.next_texture += 1
	if PREVIEW_STATE.next_texture == 0 do PREVIEW_STATE.next_texture = 1

	vp.allocator = a
	vp.handle = CoreEditor.Preview_Viewport_Handle(PREVIEW_STATE.next_viewport)
	vp.alive = true
	vp.actor = desc.actor
	vp.width = clamp(desc.width == 0 ? 256 : desc.width, 1, PREVIEW_VIEWPORT_MAX_DIMENSION)
	vp.height = clamp(desc.height == 0 ? 256 : desc.height, 1, PREVIEW_VIEWPORT_MAX_DIMENSION)
	vp.visible = desc.visible
	clear := desc.clear_colour
	if clear == ([4]f32{}) do clear = {0.08, 0.09, 0.11, 1}
	vp.clear_colour = clear
	vp.camera = preview_camera_sanitize(desc.camera)
	vp.texture_id = PREVIEW_TEXTURE_ID_BASE + PREVIEW_STATE.next_texture
	vp.target_dirty = true
	append(&PREVIEW_STATE.viewports, vp)
	return vp.handle
}

@(private)
preview_viewport_service_update :: proc(
	instance: rawptr,
	handle: CoreEditor.Preview_Viewport_Handle,
	desc: ^CoreEditor.Preview_Viewport_Desc,
) -> bool {
	_ = instance
	if desc == nil do return false
	preview_state_lock()
	defer preview_state_unlock()
	vp := preview_viewport_find_unlocked(handle)
	if vp == nil do return false
	vp.actor = desc.actor
	vp.visible = desc.visible
	clear := desc.clear_colour
	if clear == ([4]f32{}) do clear = {0.08, 0.09, 0.11, 1}
	vp.clear_colour = clear
	vp.camera = preview_camera_sanitize(desc.camera)
	new_w := clamp(desc.width == 0 ? vp.width : desc.width, 1, PREVIEW_VIEWPORT_MAX_DIMENSION)
	new_h := clamp(desc.height == 0 ? vp.height : desc.height, 1, PREVIEW_VIEWPORT_MAX_DIMENSION)
	if new_w != vp.width || new_h != vp.height {
		vp.width = new_w
		vp.height = new_h
		vp.target_dirty = true
	}
	return true
}

@(private)
preview_viewport_service_destroy :: proc(
	instance: rawptr,
	handle: CoreEditor.Preview_Viewport_Handle,
) {
	_ = instance
	if handle == CoreEditor.PREVIEW_VIEWPORT_HANDLE_INVALID do return
	preview_state_lock()
	defer preview_state_unlock()
	for i := 0; i < len(PREVIEW_STATE.viewports); i += 1 {
		vp := PREVIEW_STATE.viewports[i]
		if vp == nil || vp.handle != handle do continue
		ordered_remove(&PREVIEW_STATE.viewports, i)
		vp.alive = false
		// GPU targets are retired to the render thread when one exists; a
		// headless viewport owns no GPU resources and frees immediately.
		if vp.target_ready || vp.color_image.image != {} || vp.depth_image.image != {} {
			append(&PREVIEW_STATE.retired_viewports, vp)
		} else {
			free(vp, vp.allocator)
		}
		return
	}
}

@(private)
preview_viewport_service_set_visible :: proc(
	instance: rawptr,
	handle: CoreEditor.Preview_Viewport_Handle,
	visible: bool,
) -> bool {
	_ = instance
	preview_state_lock()
	defer preview_state_unlock()
	vp := preview_viewport_find_unlocked(handle)
	if vp == nil do return false
	if vp.visible == visible do return true
	vp.visible = visible
	return true
}

@(private)
preview_viewport_service_resize :: proc(
	instance: rawptr,
	handle: CoreEditor.Preview_Viewport_Handle,
	width, height: u32,
) -> bool {
	_ = instance
	if width == 0 || height == 0 do return false
	preview_state_lock()
	defer preview_state_unlock()
	vp := preview_viewport_find_unlocked(handle)
	if vp == nil do return false
	new_w := clamp(width, 1, PREVIEW_VIEWPORT_MAX_DIMENSION)
	new_h := clamp(height, 1, PREVIEW_VIEWPORT_MAX_DIMENSION)
	if new_w == vp.width && new_h == vp.height do return true
	vp.width = new_w
	vp.height = new_h
	vp.target_dirty = true
	return true
}

@(private)
preview_viewport_service_texture_handle :: proc(
	instance: rawptr,
	handle: CoreEditor.Preview_Viewport_Handle,
) -> u32 {
	_ = instance
	preview_state_lock()
	defer preview_state_unlock()
	vp := preview_viewport_find_unlocked(handle)
	if vp == nil do return 0
	return vp.texture_id
}

@(private)
preview_viewport_service_camera :: proc(
	instance: rawptr,
	handle: CoreEditor.Preview_Viewport_Handle,
	out: ^CoreEditor.Preview_Viewport_Camera,
) -> bool {
	_ = instance
	if out == nil do return false
	preview_state_lock()
	defer preview_state_unlock()
	vp := preview_viewport_find_unlocked(handle)
	if vp == nil do return false
	out^ = vp.camera
	return true
}

@(private)
preview_viewport_service_set_camera :: proc(
	instance: rawptr,
	handle: CoreEditor.Preview_Viewport_Handle,
	camera: ^CoreEditor.Preview_Viewport_Camera,
) -> bool {
	_ = instance
	if camera == nil do return false
	preview_state_lock()
	defer preview_state_unlock()
	vp := preview_viewport_find_unlocked(handle)
	if vp == nil do return false
	vp.camera = preview_camera_sanitize(camera^)
	return true
}

@(private)
preview_viewport_service_destroy_abi :: proc(instance: rawptr) {
	if instance == nil do return
	preview_state_lock()
	for i := len(PREVIEW_STATE.viewports) - 1; i >= 0; i -= 1 {
		vp := PREVIEW_STATE.viewports[i]
		if vp == nil do continue
		vp.alive = false
		if vp.external_bound {
			gpu_ui_external_unbind(vp.texture_id)
			vp.external_bound = false
		}
		if vp.target_ready {
			preview_viewport_destroy_target(vp)
		}
		free(vp, vp.allocator)
	}
	clear(&PREVIEW_STATE.viewports)
	for i := len(PREVIEW_STATE.retired_viewports) - 1; i >= 0; i -= 1 {
		vp := PREVIEW_STATE.retired_viewports[i]
		if vp == nil do continue
		if vp.target_ready do preview_viewport_destroy_target(vp)
		free(vp, vp.allocator)
	}
	clear(&PREVIEW_STATE.retired_viewports)
	preview_state_unlock()
	free(cast(^CoreEditor.Preview_Viewport_Service_ABI)instance, context.allocator)
}

@(private)
new_preview_viewport_service :: proc(allocator := context.allocator) -> ^CoreEditor.Preview_Viewport_Service_ABI {
	svc := new(CoreEditor.Preview_Viewport_Service_ABI, allocator)
	if svc == nil do return nil
	svc.instance = cast(rawptr)svc
	svc.destroy = preview_viewport_service_destroy_abi
	svc.create = preview_viewport_service_create
	svc.update = preview_viewport_service_update
	svc.destroy_viewport = preview_viewport_service_destroy
	svc.set_visible = preview_viewport_service_set_visible
	svc.resize = preview_viewport_service_resize
	svc.texture_handle = preview_viewport_service_texture_handle
	svc.camera = preview_viewport_service_camera
	svc.set_camera = preview_viewport_service_set_camera
	return svc
}
