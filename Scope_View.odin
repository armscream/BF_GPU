// Engine/src/Modules/BF_GPU/Scope_View.odin
//
// Auxiliary scope view. When active the renderer appends a synthetic GPU camera
// with the active camera's view and a narrower projection, renders the scene
// into a small offscreen HDR + depth target using the main culling/draw lists
// (the narrower frustum is a subset of the main frustum), resolves it through
// the regular composite pipeline into a display-referred target, and the main
// composite samples that target inside the scope lens mask. Screen-space mode
// skips the geometry pass and remaps the main HDR/depth sample UVs instead.

package BF_GPU

import "core:log"
import "core:math"
import "core:sync"
import vk "vendor:vulkan"

import Core "../../Core"
import mth "../../Core/BF_Math"

SCOPE_VIEW_MAX_DIMENSION :: u32(2048)
SCOPE_HYBRID_AUX_THRESHOLD :: f32(3.0)

@(private)
SCOPE_SETTINGS_STATE :: struct {
	lock:      sync.Mutex,
	has_value: bool,
	settings:  Core.Renderer_Scope_Settings,
}

@(private)
SCOPE_SETTINGS: SCOPE_SETTINGS_STATE

Frame_Scope_State :: struct {
	settings:      Core.Renderer_Scope_Settings,
	mode:          Core.Renderer_Scope_Mode,
	camera_entity: u32,
	camera_dense:  u32,
	extent:        vk.Extent2D,
}

@(private)
FRAME_SCOPE: Frame_Scope_State

Scope_Target_State :: struct {
	hdr:               Post_Target,
	depth:             Post_Target,
	depth_sample_view: vk.ImageView,
	display:           Post_Target,
	// Temperature G-buffer rendered with the auxiliary scope camera so the
	// fused thermal inset matches the magnified scope/NVG FOV exactly.
	thermal:           Post_Target,
	extent:            vk.Extent2D,
	format:            Image_Format,
	ready:             bool,
}

@(private)
SCOPE_TARGET_STATE: Scope_Target_State

@(private)
scope_mask_magnification_scale :: proc() -> f32 {
	// The square scope target maps into a circle of radius lens_radius in
	// aspect-corrected screen space, whose diameter spans 2 * lens_radius of
	// screen height. Compensate the focal length so settings.magnification is
	// the apparent magnification through the glass; the scope FOV is
	// main_fov * (2 * lens_radius) / magnification, i.e. smaller than the main
	// view when zoomed in.
	return 1.0 / max(2.0 * FRAME_SCOPE.settings.lens_radius, 0.01)
}

@(private)
scope_settings_sanitize :: proc(settings: Core.Renderer_Scope_Settings) -> Core.Renderer_Scope_Settings {
	s := settings

	if math.is_nan(s.magnification) || s.magnification < 1.0 do s.magnification = 1.0
	if s.magnification > 64.0 do s.magnification = 64.0

	res := s.resolution
	if res == 0 {
		switch {
		case s.magnification <= 2.0: res = 256
		case s.magnification <= 4.0: res = 384
		case s.magnification <= 6.0: res = 512
		case:                       res = 768
		}
	}
	s.resolution = clamp(res, 64, SCOPE_VIEW_MAX_DIMENSION)

	if math.is_nan(s.lens_radius) || s.lens_radius <= 0.0 do s.lens_radius = 0.46
	if s.lens_radius > 2.0 do s.lens_radius = 2.0
	if math.is_nan(s.lens_softness) || s.lens_softness <= 0.0 do s.lens_softness = 0.035
	for i in 0 ..< 2 {
		v := s.lens_center[i]
		if math.is_nan(v) || math.is_inf(v) do s.lens_center[i] = 0.5
	}
	if math.is_nan(s.aux_near_plane) || s.aux_near_plane < 0.0 do s.aux_near_plane = 0.0
	if !(s.lens_distortion >= -0.2 && s.lens_distortion <= 0.4) do s.lens_distortion = 0.0
	if !(s.chromatic_aberration >= 0.0 && s.chromatic_aberration <= 0.05) do s.chromatic_aberration = 0.0
	if !(s.edge_blur >= 0.0 && s.edge_blur <= 0.05) do s.edge_blur = 0.0
	if !(s.focus >= 0.0 && s.focus <= 1.0) do s.focus = 0.0
	if !(s.focus_distance >= 0.0 && s.focus_distance <= 10000.0) do s.focus_distance = 0.0
	if !(s.vignette >= 0.0 && s.vignette <= 1.0) do s.vignette = 0.0
	if !(s.eye_relief >= 0.0 && s.eye_relief <= 1.0) do s.eye_relief = 0.0
	if !(s.parallax >= 0.0 && s.parallax <= 1.0) do s.parallax = 0.0
	if !(s.reticle_brightness >= 0.0 && s.reticle_brightness <= 1.0) do s.reticle_brightness = 0.0
	for i in 0 ..< 2 {
		if math.is_nan(s.motion[i]) || math.is_inf(s.motion[i]) do s.motion[i] = 0.0
		s.motion[i] = clamp(s.motion[i], -2.0, 2.0)
	}
	return s
}

scope_view_set_settings :: proc(settings: Core.Renderer_Scope_Settings) {
	sync.mutex_lock(&SCOPE_SETTINGS.lock)
	SCOPE_SETTINGS.settings = scope_settings_sanitize(settings)
	SCOPE_SETTINGS.has_value = true
	sync.mutex_unlock(&SCOPE_SETTINGS.lock)
}

scope_view_get_settings :: proc() -> Core.Renderer_Scope_Settings {
	sync.mutex_lock(&SCOPE_SETTINGS.lock)
	defer sync.mutex_unlock(&SCOPE_SETTINGS.lock)
	if !SCOPE_SETTINGS.has_value do return Core.renderer_scope_settings_default()
	return scope_settings_sanitize(SCOPE_SETTINGS.settings)
}

@(private)
scope_aux_supported :: proc() -> bool {
	return vulkan_traditional_initialized() &&
		vulkan_traditional_geometry_ready() &&
		vulkan_traditional_msaa_samples() == 1
}

scope_view_begin_upload :: proc() {
	settings := scope_view_get_settings()

	mode := settings.mode
	switch mode {
	case .Off:
	case .Hybrid:
		mode = settings.magnification >= SCOPE_HYBRID_AUX_THRESHOLD ? .Auxiliary : .Screen_Space
	case .Screen_Space, .Auxiliary:
	}
	if mode == .Auxiliary && !scope_aux_supported() do mode = .Screen_Space
	if view_panes_active() do mode = .Off

	FRAME_SCOPE.settings = settings
	FRAME_SCOPE.mode = mode
	FRAME_SCOPE.camera_entity = INVALID_INDEX
	FRAME_SCOPE.camera_dense = INVALID_INDEX
	FRAME_SCOPE.extent = vk.Extent2D{width = settings.resolution, height = settings.resolution}
}

scope_view_update_cameras :: proc(gpu: ^GPU_Scene, scene: ^Render_Scene, base_entity: u32) {
	_ = scene
	if FRAME_SCOPE.mode != .Auxiliary do return
	if view_panes_frame_count() > 0 {
		FRAME_SCOPE.mode = .Screen_Space
		return
	}
	if gpu == nil || gpu.frame_active_camera == INVALID_INDEX ||
	   int(gpu.frame_active_camera) >= len(gpu.cameras.data) {
		FRAME_SCOPE.mode = .Screen_Space
		return
	}

	base := gpu.cameras.data[int(gpu.frame_active_camera)]
	focal_y := base.proj_vulkan[5]
	if math.abs(focal_y) <= 1e-6 || base.proj_vulkan[11] == 0 {
		FRAME_SCOPE.mode = .Screen_Space
		return
	}

	settings := FRAME_SCOPE.settings
	// proj_vulkan carries the Y flip, so [5] is negative; preserve its sign and
	// derive the X focal from the absolute value for the square scope aspect.
	effective_mag := settings.magnification * scope_mask_magnification_scale()
	f_abs := math.abs(focal_y) * effective_mag
	f_signed := focal_y * effective_mag
	aspect := f32(FRAME_SCOPE.extent.width) / f32(max(FRAME_SCOPE.extent.height, 1))

	near := base.params[0]
	far := base.params[1]
	if settings.aux_near_plane > near {
		near = min(settings.aux_near_plane, far - 1e-3)
	}

	proj: mth.Mat4
	proj[0] = f_abs / aspect
	proj[5] = f_signed
	proj[10] = far / (near - far)
	proj[11] = -1.0
	proj[14] = (far * near) / (near - far)

	scope_cam := base
	scope_cam.proj_vulkan = proj
	if inv, ok := mat4_inverse(scope_cam.proj_vulkan); ok do scope_cam.proj_vulkan_inv = inv
	scope_cam.view_proj_vulkan = mat4_mul(scope_cam.proj_vulkan, scope_cam.view)
	if inv, ok := mat4_inverse(scope_cam.view_proj_vulkan); ok do scope_cam.view_proj_vulkan_inv = inv
	scope_cam.params = mth.Vec4{near, far, 0, 0}

	dense := u32(len(gpu.cameras.data))
	append(&gpu.cameras.data, scope_cam)
	sparse_map_assign(&gpu.sparse.cameras, base_entity, dense)
	gpu.cameras.dense_used = u32(len(gpu.cameras.data))
	FRAME_SCOPE.camera_entity = base_entity
	FRAME_SCOPE.camera_dense = dense
}

@(private)
scope_view_targets_allocated :: proc() -> bool {
	return SCOPE_TARGET_STATE.ready ||
		SCOPE_TARGET_STATE.hdr.image != {} ||
		SCOPE_TARGET_STATE.depth.image != {} ||
		SCOPE_TARGET_STATE.display.image != {} ||
		SCOPE_TARGET_STATE.thermal.image != {} ||
		SCOPE_TARGET_STATE.depth_sample_view != {}
}

@(private)
scope_view_destroy_targets :: proc() {
	device := BF_GPU_STATE.vulkan.device
	if SCOPE_TARGET_STATE.depth_sample_view != {} && device != nil {
		vk.DestroyImageView(device, SCOPE_TARGET_STATE.depth_sample_view, nil)
	}
	post_chain_destroy_target(&SCOPE_TARGET_STATE.depth)
	post_chain_destroy_target(&SCOPE_TARGET_STATE.hdr)
	post_chain_destroy_target(&SCOPE_TARGET_STATE.display)
	post_chain_destroy_target(&SCOPE_TARGET_STATE.thermal)
	SCOPE_TARGET_STATE = {}
}

@(private)
scope_view_create_targets :: proc(display_format: Image_Format) -> bool {
	extent := FRAME_SCOPE.extent
	if extent.width == 0 || extent.height == 0 do return false
	image_extent := Image_Extent_2D{width = extent.width, height = extent.height}

	hdr, hdr_ok := post_chain_create_target(
		post_chain_hdr_format(),
		image_extent,
		{.Color_Attachment, .Sampled},
	)
	if !hdr_ok do return false

	depth, depth_ok := post_chain_create_target(
		.D32_Sfloat_S8_Uint,
		image_extent,
		{.Depth_Stencil_Attachment, .Sampled},
	)
	if !depth_ok {
		post_chain_destroy_target(&hdr)
		return false
	}

	display, display_ok := post_chain_create_target(
		display_format,
		image_extent,
		{.Color_Attachment, .Sampled},
	)
	if !display_ok {
		post_chain_destroy_target(&depth)
		post_chain_destroy_target(&hdr)
		return false
	}

	thermal, thermal_ok := post_chain_create_target(
		.R16_Unorm,
		image_extent,
		{.Color_Attachment, .Sampled},
	)
	if !thermal_ok {
		log.warn("[BF_GPU/Vulkan] scope view: thermal target unavailable; thermal overlay disabled")
	}

	entry, entry_ok := VULKAN_IMAGE_MAP[depth.handle]
	if !entry_ok || entry == nil {
		post_chain_destroy_target(&thermal)
		post_chain_destroy_target(&display)
		post_chain_destroy_target(&depth)
		post_chain_destroy_target(&hdr)
		return false
	}

	depth_view_desc := image_view_description_default(depth.handle, .View_2D, .D32_Sfloat_S8_Uint)
	depth_view_desc.base_mip = 0
	depth_view_desc.mip_count = 1
	depth_view_desc.base_layer = 0
	depth_view_desc.layer_count = 1
	depth_sample_view, sample_ok := vulkan_create_image_view_for_image(entry, depth_view_desc, {.DEPTH})
	if !sample_ok || depth_sample_view == {} {
		post_chain_destroy_target(&thermal)
		post_chain_destroy_target(&display)
		post_chain_destroy_target(&depth)
		post_chain_destroy_target(&hdr)
		return false
	}

	SCOPE_TARGET_STATE = Scope_Target_State{
		hdr               = hdr,
		depth             = depth,
		depth_sample_view = depth_sample_view,
		display           = display,
		thermal           = thermal,
		extent            = extent,
		format            = display_format,
		ready             = false,
	}
	return true
}

scope_view_prepare_frame :: proc() -> bool {
	if !vulkan_traditional_initialized() || BF_GPU_STATE.vulkan.device == nil do return false
	if FRAME_SCOPE.mode == .Off do return true
	if view_panes_frame_count() > 0 {
		FRAME_SCOPE.mode = .Off
		return true
	}
	if FRAME_SCOPE.mode == .Auxiliary && FRAME_SCOPE.camera_entity == INVALID_INDEX {
		FRAME_SCOPE.mode = .Screen_Space
	}

	display_format := vk_to_image_format(BF_GPU_STATE.vulkan.swapchain.format)
	need_recreate := !SCOPE_TARGET_STATE.ready ||
		SCOPE_TARGET_STATE.extent.width != FRAME_SCOPE.extent.width ||
		SCOPE_TARGET_STATE.extent.height != FRAME_SCOPE.extent.height ||
		SCOPE_TARGET_STATE.format != display_format ||
		SCOPE_TARGET_STATE.hdr.image == {} ||
		SCOPE_TARGET_STATE.depth.image == {} ||
		SCOPE_TARGET_STATE.display.image == {} ||
		SCOPE_TARGET_STATE.thermal.image == {}
	if need_recreate {
		if scope_view_targets_allocated() {
			_ = vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)
			scope_view_destroy_targets()
		}
		if !scope_view_create_targets(display_format) {
			FRAME_SCOPE.mode = .Off
			SCOPE_TARGET_STATE.ready = false
			log.warn("[BF_GPU/Vulkan] scope view: target creation failed; scope disabled")
			return false
		}
	}
	SCOPE_TARGET_STATE.ready = true
	return true
}

scope_view_shutdown :: proc() {
	if BF_GPU_STATE.vulkan.device != nil {
		_ = vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)
	}
	scope_view_destroy_targets()
	SCOPE_TARGET_STATE = {}
	FRAME_SCOPE = {}
}

scope_view_frame_active :: proc() -> bool {
	return FRAME_SCOPE.mode != .Off &&
		SCOPE_TARGET_STATE.ready &&
		SCOPE_TARGET_STATE.display.image != {} &&
		view_panes_frame_count() == 0
}

scope_view_frame_aux :: proc() -> bool {
	if !scope_view_frame_active() do return false
	return FRAME_SCOPE.mode == .Auxiliary &&
		FRAME_SCOPE.camera_entity != INVALID_INDEX &&
		SCOPE_TARGET_STATE.hdr.image != {} &&
		SCOPE_TARGET_STATE.depth.image != {}
}

scope_view_overlay_active :: proc() -> bool {
	return scope_view_frame_active()
}

scope_view_display_view :: proc() -> vk.ImageView {
	if !SCOPE_TARGET_STATE.ready do return {}
	return SCOPE_TARGET_STATE.display.view
}

// Thermal target rendered with the auxiliary scope camera; empty in
// screen-space mode (the main thermal target already matches that source).
scope_view_thermal_view :: proc() -> vk.ImageView {
	if FRAME_SCOPE.mode != .Auxiliary do return {}
	if FRAME_SCOPE.camera_entity == INVALID_INDEX do return {}
	return SCOPE_TARGET_STATE.thermal.view
}

scope_view_source_views :: proc() -> (
	view: vk.ImageView,
	depth_view: vk.ImageView,
	aux: bool,
	ok: bool,
) {
	if scope_view_frame_aux() {
		return SCOPE_TARGET_STATE.hdr.view, SCOPE_TARGET_STATE.depth_sample_view, true, true
	}
	return {}, {}, false, false
}

scope_view_overlay_lens :: proc() -> (center_x, center_y, radius, softness: f32) {
	s := FRAME_SCOPE.settings
	return s.lens_center[0], s.lens_center[1], s.lens_radius, s.lens_softness
}

render_pass_scope_view :: proc(ctx: ^Frame_Context_State) -> Frame_Pass_Desc {
	_ = ctx
	return Frame_Pass_Desc{
		name   = "BF_GPU.ScopeView",
		phase  = .Frame,
		queue  = .Graphics,
		record = render_record_scope_view,
	}
}

render_pass_scope_resolve :: proc(ctx: ^Frame_Context_State) -> Frame_Pass_Desc {
	_ = ctx
	return Frame_Pass_Desc{
		name   = "BF_GPU.ScopeResolve",
		phase  = .Frame,
		queue  = .Graphics,
		record = render_record_scope_resolve,
	}
}

@(private)
scope_upload_frame_context :: proc(
	rec: ^Frame_Recorder,
	ctx: ^Gpu_Frame_Global_Context,
) -> bool {
	if rec == nil || rec.ctx == nil || ctx == nil do return false
	entry := VULKAN_BUFFER_MAP[rec.ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].handle]
	if entry == nil || entry.buffer == {} do return false
	cmd := frame_recorder_command_buffer(rec)
	if cmd == {} do return false

	frame_recorder_buffer_barrier(
		cmd, entry.buffer, 0, vk.DeviceSize(size_of(Gpu_Frame_Global_Context)),
		{.COMPUTE_SHADER, .VERTEX_SHADER, .FRAGMENT_SHADER, .DRAW_INDIRECT},
		{.SHADER_READ, .INDIRECT_COMMAND_READ},
		{.TRANSFER}, {.TRANSFER_WRITE},
	)
	vk.CmdUpdateBuffer(
		cmd, entry.buffer, 0, vk.DeviceSize(size_of(Gpu_Frame_Global_Context)), rawptr(ctx),
	)
	frame_recorder_buffer_barrier(
		cmd, entry.buffer, 0, vk.DeviceSize(size_of(Gpu_Frame_Global_Context)),
		{.TRANSFER}, {.TRANSFER_WRITE},
		{.COMPUTE_SHADER, .VERTEX_SHADER, .FRAGMENT_SHADER, .DRAW_INDIRECT},
		{.SHADER_READ, .INDIRECT_COMMAND_READ},
	)
	return true
}

@(private)
render_record_scope_view :: proc(rec: ^Frame_Recorder) -> bool {
	if !scope_view_frame_aux() do return true
	if rec == nil || rec.ctx == nil do return true
	cmd := frame_recorder_command_buffer(rec)
	if cmd == {} do return true

	saved := rec.ctx.frame_ctx
	patched := saved
	extent := FRAME_SCOPE.extent
	patched.screen_width = f32(extent.width)
	patched.screen_height = f32(extent.height)
	patched.tile_count_x = (extent.width + FORWARD_PLUS_TILE_SIZE - 1) / FORWARD_PLUS_TILE_SIZE
	patched.tile_count_y = (extent.height + FORWARD_PLUS_TILE_SIZE - 1) / FORWARD_PLUS_TILE_SIZE
	patched.active_camera_entity = FRAME_SCOPE.camera_entity
	patched.enable_forward_plus_point_lights = 0
	patched.enable_forward_plus_spot_lights = 0

	rec.ctx.frame_ctx = patched
	if !scope_upload_frame_context(rec, &rec.ctx.frame_ctx) {
		rec.ctx.frame_ctx = saved
		return true
	}
	defer {
		rec.ctx.frame_ctx = saved
		_ = scope_upload_frame_context(rec, &rec.ctx.frame_ctx)
	}

	saved_camera := BF_GPU_STATE.module.gpu.frame_active_camera
	BF_GPU_STATE.module.gpu.frame_active_camera = FRAME_SCOPE.camera_dense
	defer {
		BF_GPU_STATE.module.gpu.frame_active_camera = saved_camera
	}

	return scope_record_geometry(cmd, rec.ctx)
}

@(private)
scope_record_geometry :: proc(cmd: vk.CommandBuffer, frame_ctx: ^Frame_Context_State) -> bool {
	st := &VULKAN_TRADITIONAL_STATE
	if !st.initialized || !vulkan_traditional_geometry_ready() do return true
	hdr := &SCOPE_TARGET_STATE.hdr
	depth := &SCOPE_TARGET_STATE.depth
	if hdr.image == {} || hdr.view == {} || depth.image == {} || depth.view == {} do return false

	opaque_raw := traditional_pick(st.pipeline_opaque, st.pipeline_opaque_static)
	transparent_raw := traditional_pick(st.pipeline_transparent, st.pipeline_transparent_static)
	back_raw := traditional_pick(st.pipeline_opaque_cull_back, st.pipeline_opaque_cull_back_static)
	if !traditional_backface_cull_enabled() do back_raw = nil

	opaque_pipeline, layout := vulkan_pipeline_vk(opaque_raw)
	transparent_pipeline, _ := vulkan_pipeline_vk(transparent_raw)
	opaque_back_pipeline, _ := vulkan_pipeline_vk(back_raw)
	if opaque_back_pipeline == {} do opaque_back_pipeline = opaque_pipeline
	if opaque_pipeline == {} || transparent_pipeline == {} || layout == {} do return false

	split_opaque := !BF_GPU_STATE.module.gpu.cpu_visibility &&
		indirect_count_compaction_active(frame_ctx)

	if hdr.layout != .COLOR_ATTACHMENT_OPTIMAL {
		post_chain_transition_color(cmd, hdr.image, hdr.layout, .COLOR_ATTACHMENT_OPTIMAL)
		hdr.layout = .COLOR_ATTACHMENT_OPTIMAL
	}
	if depth.layout != .DEPTH_STENCIL_ATTACHMENT_OPTIMAL {
		vulkan_traditional_transition_depth_image(cmd, depth.image, depth.layout, .DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
		depth.layout = .DEPTH_STENCIL_ATTACHMENT_OPTIMAL
	}

	extent := SCOPE_TARGET_STATE.extent
	viewport := vk.Viewport {
		x        = 0.0,
		y        = 0.0,
		width    = f32(extent.width),
		height   = f32(extent.height),
		minDepth = 0.0,
		maxDepth = 1.0,
	}
	scissor := vk.Rect2D{offset = vk.Offset2D{x = 0, y = 0}, extent = extent}
	vk.CmdSetViewport(cmd, 0, 1, &viewport)
	vk.CmdSetScissor(cmd, 0, 1, &scissor)
	if ib := traditional_index_buffer(); ib != {} {
		vk.CmdBindIndexBuffer(cmd, ib, 0, .UINT32)
	}

	base_pc := vulkan_traditional_base_pc(frame_ctx)
	base_pc.debug_view = 0

	fid := int(BF_GPU_STATE.vulkan.frame_index)
	if fid < 0 || fid >= MAX_FRAMES_IN_FLIGHT do return false

	color_attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = hdr.view,
		imageLayout = .COLOR_ATTACHMENT_OPTIMAL,
		loadOp      = .CLEAR,
		storeOp     = .STORE,
		clearValue  = vk.ClearValue {
			color = vk.ClearColorValue{float32 = [4]f32{0.0, 0.0, 0.0, 1.0}},
		},
	}
	depth_attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = depth.view,
		imageLayout = .DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		loadOp      = .CLEAR,
		storeOp     = .STORE,
		clearValue  = vk.ClearValue {
			depthStencil = vk.ClearDepthStencilValue{depth = 1.0, stencil = 0},
		},
	}
	stencil_attachment := depth_attachment

	rendering_info := vk.RenderingInfo {
		sType = .RENDERING_INFO,
		renderArea = vk.Rect2D {
			offset = vk.Offset2D{x = 0, y = 0},
			extent = extent,
		},
		layerCount           = 1,
		colorAttachmentCount = 1,
		pColorAttachments    = &color_attachment,
		pDepthAttachment     = &depth_attachment,
		pStencilAttachment   = &stencil_attachment,
	}
	vk.CmdBeginRendering(cmd, &rendering_info)
	vulkan_descriptor_bind_sets(cmd, .GRAPHICS, layout, 0, 3, fid)

	opaque_ok := true
	if !split_opaque {
		opaque_ok = vulkan_traditional_draw_pass(
			cmd, frame_ctx, opaque_pipeline, layout, base_pc,
			TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_BACK,
		)
	} else {
		opaque_ok = vulkan_traditional_draw_pass(
			cmd, frame_ctx, opaque_back_pipeline, layout, base_pc,
			TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_BACK,
		) && vulkan_traditional_draw_pass(
			cmd, frame_ctx, opaque_pipeline, layout, base_pc,
			TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_NONE,
		)
	}
	if !opaque_ok {
		vk.CmdEndRendering(cmd)
		return false
	}

	vulkan_imposter_record(cmd, frame_ctx)

	post_chain_draw_sky(cmd, frame_ctx)
	vulkan_descriptor_bind_sets(cmd, .GRAPHICS, layout, 0, 3, fid)

	if TR_TRANSPARENT_VALID {
		vulkan_traditional_draw_transparent(cmd, transparent_pipeline, layout, base_pc)
	} else if !vulkan_traditional_draw_pass(
		cmd, frame_ctx, transparent_pipeline, layout, base_pc,
		TR_PASS_TRANSPARENT, COMPACT_CLASS_TRANSPARENT,
	) {
		vk.CmdEndRendering(cmd)
		return false
	}

	terrain_consume_generated()
	if terrain_mesh_active() {
		_ = terrain_mesh_record_indirect(cmd)
	}

	vk.CmdEndRendering(cmd)

	// Thermal G-buffer with the same auxiliary camera and depth buffer while the
	// scope depth attachment is still in its attachment layout.
	if !scope_record_thermal(cmd, frame_ctx, base_pc, split_opaque) {
		return false
	}

	post_chain_transition_color(cmd, hdr.image, hdr.layout, .SHADER_READ_ONLY_OPTIMAL)
	hdr.layout = .SHADER_READ_ONLY_OPTIMAL
	vulkan_traditional_transition_depth_image(cmd, depth.image, depth.layout, .DEPTH_STENCIL_READ_ONLY_OPTIMAL)
	depth.layout = .DEPTH_STENCIL_READ_ONLY_OPTIMAL
	return true
}

@(private)
scope_record_thermal :: proc(
	cmd: vk.CommandBuffer,
	frame_ctx: ^Frame_Context_State,
	base_pc: PC_Traditional_Meshlet_Pass,
	split_opaque: bool,
) -> bool {
	st := &VULKAN_TRADITIONAL_STATE
	target := &SCOPE_TARGET_STATE.thermal
	if target.image == {} || target.view == {} do return true

	transition_unused :: #force_inline proc(cmd: vk.CommandBuffer, target: ^Post_Target) {
		if target.layout == .UNDEFINED {
			post_chain_transition_color(cmd, target.image, .UNDEFINED, .COLOR_ATTACHMENT_OPTIMAL)
			post_chain_transition_color(cmd, target.image, .COLOR_ATTACHMENT_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL)
			target.layout = .SHADER_READ_ONLY_OPTIMAL
		}
	}

	if BF_GPU_STATE.module.settings.post.thermal_mode == .Off {
		transition_unused(cmd, target)
		return true
	}
	pipeline, layout := vulkan_pipeline_vk(traditional_pick(st.pipeline_thermal, st.pipeline_thermal_static))
	if pipeline == {} || layout == {} {
		transition_unused(cmd, target)
		return true
	}

	if target.layout != .COLOR_ATTACHMENT_OPTIMAL {
		post_chain_transition_color(cmd, target.image, target.layout, .COLOR_ATTACHMENT_OPTIMAL)
		target.layout = .COLOR_ATTACHMENT_OPTIMAL
	}
	extent := target.extent
	color_attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = target.view,
		imageLayout = .COLOR_ATTACHMENT_OPTIMAL,
		loadOp      = .CLEAR,
		storeOp     = .STORE,
		clearValue  = vk.ClearValue{color = vk.ClearColorValue{float32 = [4]f32{0, 0, 0, 0}}},
	}
	depth_attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = SCOPE_TARGET_STATE.depth.view,
		imageLayout = .DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		loadOp      = .LOAD,
		storeOp     = .STORE,
		clearValue  = vk.ClearValue{depthStencil = vk.ClearDepthStencilValue{depth = 1.0, stencil = 0}},
	}
	rendering_info := vk.RenderingInfo {
		sType = .RENDERING_INFO,
		renderArea = vk.Rect2D{offset = {0, 0}, extent = extent},
		layerCount = 1,
		colorAttachmentCount = 1,
		pColorAttachments = &color_attachment,
		pDepthAttachment = &depth_attachment,
		pStencilAttachment = &depth_attachment,
	}
	vk.CmdBeginRendering(cmd, &rendering_info)

	viewport := vk.Viewport {
		x = 0, y = 0,
		width = f32(extent.width), height = f32(extent.height),
		minDepth = 0, maxDepth = 1,
	}
	scissor := vk.Rect2D{offset = {0, 0}, extent = extent}
	vk.CmdSetViewport(cmd, 0, 1, &viewport)
	vk.CmdSetScissor(cmd, 0, 1, &scissor)
	if ib := traditional_index_buffer(); ib != {} {
		vk.CmdBindIndexBuffer(cmd, ib, 0, .UINT32)
	}
	fid := int(BF_GPU_STATE.vulkan.frame_index)
	if fid < 0 || fid >= MAX_FRAMES_IN_FLIGHT {
		vk.CmdEndRendering(cmd)
		return false
	}
	vulkan_descriptor_bind_sets(cmd, .GRAPHICS, layout, 0, 3, fid)

	ok := true
	if !split_opaque {
		ok = vulkan_traditional_draw_pass(
			cmd, frame_ctx, pipeline, layout, base_pc,
			TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_BACK,
		)
	} else {
		ok = vulkan_traditional_draw_pass(
			cmd, frame_ctx, pipeline, layout, base_pc,
			TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_BACK,
		) && vulkan_traditional_draw_pass(
			cmd, frame_ctx, pipeline, layout, base_pc,
			TR_PASS_OPAQUE, COMPACT_CLASS_OPAQUE_NONE,
		)
	}
	if ok {
		thermal_pipeline := rawptr(nil)
		if DEBUG_STATE.terrain_generated && DEBUG_STATE.terrain_generated_thermal_pipeline != nil {
			thermal_pipeline = DEBUG_STATE.terrain_generated_thermal_pipeline
		} else if DEBUG_STATE.terrain_thermal_pipeline != nil {
			thermal_pipeline = DEBUG_STATE.terrain_thermal_pipeline
		}
		if thermal_pipeline != nil {
			_ = terrain_mesh_record_indirect(cmd, thermal_pipeline)
		}
	}

	vk.CmdEndRendering(cmd)
	post_chain_transition_color(cmd, target.image, .COLOR_ATTACHMENT_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL)
	target.layout = .SHADER_READ_ONLY_OPTIMAL
	return ok
}

@(private)
render_record_scope_resolve :: proc(rec: ^Frame_Recorder) -> bool {
	if !scope_view_frame_active() do return true
	if rec == nil || rec.ctx == nil do return true
	cmd := frame_recorder_command_buffer(rec)
	if cmd == {} do return true

	st := &BF_GPU_STATE.vulkan.post_chain
	if st.pipeline_composite == nil do return true
	display := &SCOPE_TARGET_STATE.display
	if display.image == {} || display.view == {} do return true
	pipeline, layout := vulkan_pipeline_vk(st.pipeline_composite)
	if pipeline == {} || layout == {} do return true

	slot := int(BF_GPU_STATE.vulkan.frame_index)
	if slot < 0 || slot >= len(st.scope_sets) do return true

	saved := rec.ctx.frame_ctx
	patched := saved
	extent := FRAME_SCOPE.extent
	patched.screen_width = f32(extent.width)
	patched.screen_height = f32(extent.height)
	patched.tile_count_x = (extent.width + FORWARD_PLUS_TILE_SIZE - 1) / FORWARD_PLUS_TILE_SIZE
	patched.tile_count_y = (extent.height + FORWARD_PLUS_TILE_SIZE - 1) / FORWARD_PLUS_TILE_SIZE
	if FRAME_SCOPE.mode == .Auxiliary {
		patched.active_camera_entity = FRAME_SCOPE.camera_entity
	}
	rec.ctx.frame_ctx = patched
	if !scope_upload_frame_context(rec, &rec.ctx.frame_ctx) {
		rec.ctx.frame_ctx = saved
		return true
	}
	defer {
		rec.ctx.frame_ctx = saved
		_ = scope_upload_frame_context(rec, &rec.ctx.frame_ctx)
	}

	if display.layout != .COLOR_ATTACHMENT_OPTIMAL {
		post_chain_transition_color(cmd, display.image, display.layout, .COLOR_ATTACHMENT_OPTIMAL)
		display.layout = .COLOR_ATTACHMENT_OPTIMAL
	}
	post_chain_begin_rendering(cmd, display.view, .COLOR_ATTACHMENT_OPTIMAL, display.extent, {0, 0, 0, 0})
	vk.CmdBindPipeline(cmd, .GRAPHICS, pipeline)
	post_chain_set_viewport(cmd, display.extent)

	settings := post_settings_sanitize(BF_GPU_STATE.module.settings.post)
	exposure_state_addr: u64
	exposure := f32(1.0)
	if settings.exposure_mode == .Auto {
		_, state, ok := post_chain_exposure_buffers()
		if ok do exposure_state_addr = state.device_addr
		exposure = 1.0
	} else {
		exposure = post_chain_resolved_exposure(settings, 0)
	}

	flags := u32(POST_FLAG_SCOPE)
	if FRAME_SCOPE.settings.nvg do flags |= POST_FLAG_NVG
	mag := f32(1.0)
	if FRAME_SCOPE.mode == .Screen_Space {
		mag = FRAME_SCOPE.settings.magnification * scope_mask_magnification_scale()
	}

	pc := PC_Post_Pass {
		frame_global_context_buffer_addr = rec.ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		exposure_state_buffer_addr       = exposure_state_addr,
		param                            = 0,
		param2                           = 0,
		exposure                         = exposure,
		tonemap                          = u32(settings.tonemap),
		flags                            = flags,
		debug_view                       = 0,
		color_saturation                 = settings.color_saturation,
		color_contrast                   = settings.color_contrast,
		color_brightness                 = settings.color_brightness,
		color_gamma                      = settings.color_gamma,
		vignette_intensity               = settings.vignette_intensity,
		vignette_radius                  = settings.vignette_radius,
		color_tint_r                     = settings.color_tint[0],
		color_tint_g                     = settings.color_tint[1],
		color_tint_b                     = settings.color_tint[2],
		anti_gamma_black_floor           = settings.anti_gamma_black_floor,
		anti_gamma_noise_strength        = settings.anti_gamma_noise_strength,
		anti_gamma_noise_knee            = settings.anti_gamma_noise_knee,
		scope_center_x                   = 0,
		scope_center_y                   = 0,
		scope_radius                     = 0,
		scope_softness                   = 0,
		scope_magnification              = mag,
		// The scope resolve target is displayed inside the lens circle; this is
		// the target-pixels-per-screen-pixel scale used by screen-consistent
		// effects such as the thermal outline footprint.
		scope_pad                        = 1.0 / max(2.0 * FRAME_SCOPE.settings.lens_radius, 0.01),
	}
	post_chain_draw_fullscreen(cmd, layout, st.scope_sets[slot], pc)
	vk.CmdEndRendering(cmd)

	post_chain_transition_color(cmd, display.image, display.layout, .SHADER_READ_ONLY_OPTIMAL)
	display.layout = .SHADER_READ_ONLY_OPTIMAL
	return true
}
