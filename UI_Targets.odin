// Engine/src/Modules/BF_GPU/UI_Targets.odin
//
// Per-window UI presentation for torn-out panels.
//
// BF_UI creates each float window and submits its draw list through
// UI_Draw_Service.target_submit. This file owns the Vulkan side: a surface and
// swapchain per popup, its own vertex/index buffers, and one submit + present
// per frame. The CPU draw data is copied by UI_Draw.odin on the .PreRender
// worker; all Vulkan work runs in gpu_ui_present_targets after the main window
// has presented.
package BF_GPU

import "core:log"
import "core:mem"
import sdl "vendor:sdl3"
import vk "vendor:vulkan"
import vma "../../dependencies/odin-vma"
import "../../Core"

import CoreUI "../../Core/UI"
@(private)
POPUP_ALPHA_LOGGED: bool

GPU_UI_Target :: struct {
	window: rawptr,

	// Owned CPU copy of the float's draw list.
	vertices: [dynamic]CoreUI.UI_Draw_Vertex,
	indices:  [dynamic]u32,
	commands: [dynamic]CoreUI.UI_Draw_Command,
	revision: u64,
	width:    i32,
	height:   i32,
	valid:    bool,

	// dirty means the window must be submitted and presented on the next
	// render pass. Set by a new draw list, a move/resize/expose and a swapchain
	// recreate; cleared only after a successful present.
	dirty:              bool,
	presented_revision: u64,

	// Vulkan resources, created lazily on the render pass.
	surface:   vk.SurfaceKHR,
	swapchain: vk.SwapchainKHR,
	format:    vk.Format,
	extent:    vk.Extent2D,
	images:    []vk.Image,
	views:     []vk.ImageView,
	render_finished: []vk.Semaphore,

	acquire: vk.Semaphore,
	fence:   vk.Fence,

	command_pool:   vk.CommandPool,
	command_buffer: vk.CommandBuffer,

	vertex_buffer:   UI_GPU_Buffer,
	index_buffer:    UI_GPU_Buffer,
	buffer_revision: u64,

	initialized: bool,
}

// gpu_ui_target_mark_dirty asks the render pass to repaint a popup even when
// its draw list did not change (move, resize, expose, display density).
gpu_ui_target_mark_dirty :: proc(window: rawptr) {
	if GPU_UI_BLOCK == nil || window == nil do return
	t := ui_target_find(&GPU_UI_BLOCK.state, window)
	if t != nil do t.dirty = true
}

@(private)
ui_target_barrier :: proc(
	cmd: vk.CommandBuffer,
	image: vk.Image,
	old_layout, new_layout: vk.ImageLayout,
	src_stage, dst_stage: vk.PipelineStageFlags2,
	src_access, dst_access: vk.AccessFlags2,
) {
	barrier := vk.ImageMemoryBarrier2 {
		sType               = .IMAGE_MEMORY_BARRIER_2,
		srcStageMask        = src_stage,
		srcAccessMask       = src_access,
		dstStageMask        = dst_stage,
		dstAccessMask       = dst_access,
		oldLayout           = old_layout,
		newLayout           = new_layout,
		srcQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
		dstQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
		image               = image,
		subresourceRange    = vk.ImageSubresourceRange {
			aspectMask     = {.COLOR},
			baseMipLevel   = 0,
			levelCount     = 1,
			baseArrayLayer = 0,
			layerCount     = 1,
		},
	}
	dep := vk.DependencyInfo {
		sType                   = .DEPENDENCY_INFO,
		imageMemoryBarrierCount = 1,
		pImageMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd, &dep)
}

// ui_target_ensure_sync creates the pieces that outlive a swapchain: surface,
// acquire semaphore, fence, command pool and the command buffer.
@(private)
ui_target_ensure_sync :: proc(t: ^GPU_UI_Target) -> bool {
	if t.surface == {} {
		window := win_popup_sdl_window(t.window)
		if window == nil do return false
		if !sdl.Vulkan_CreateSurface(window, BF_GPU_STATE.vulkan.instance, nil, &t.surface) {
			log.warnf("[BF_GPU] popup: SDL_Vulkan_CreateSurface failed: %s", sdl.GetError())
			return false
		}
	}

	if t.acquire == {} {
		info := vk.SemaphoreCreateInfo{sType = .SEMAPHORE_CREATE_INFO}
		if vk.CreateSemaphore(BF_GPU_STATE.vulkan.device, &info, nil, &t.acquire) != .SUCCESS {
			return false
		}
	}

	if t.fence == {} {
		info := vk.FenceCreateInfo {
			sType = .FENCE_CREATE_INFO,
			flags = {.SIGNALED},
		}
		if vk.CreateFence(BF_GPU_STATE.vulkan.device, &info, nil, &t.fence) != .SUCCESS {
			return false
		}
	}

	if t.command_pool == {} {
		info := vk.CommandPoolCreateInfo {
			sType            = .COMMAND_POOL_CREATE_INFO,
			flags            = {.TRANSIENT, .RESET_COMMAND_BUFFER},
			queueFamilyIndex = BF_GPU_STATE.vulkan.queues.graphics,
		}
		if vk.CreateCommandPool(BF_GPU_STATE.vulkan.device, &info, nil, &t.command_pool) != .SUCCESS {
			return false
		}
	}

	if t.command_buffer == {} {
		info := vk.CommandBufferAllocateInfo {
			sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
			commandPool        = t.command_pool,
			level              = .PRIMARY,
			commandBufferCount = 1,
		}
		if vk.AllocateCommandBuffers(BF_GPU_STATE.vulkan.device, &info, &t.command_buffer) != .SUCCESS {
			return false
		}
	}

	return true
}

@(private)
ui_target_destroy_swapchain :: proc(t: ^GPU_UI_Target) {
	if BF_GPU_STATE.vulkan.device == nil {
		t.swapchain = {}
		return
	}
	for view in t.views {
		if view != {} do vk.DestroyImageView(BF_GPU_STATE.vulkan.device, view, nil)
	}
	for semaphore in t.render_finished {
		if semaphore != {} do vk.DestroySemaphore(BF_GPU_STATE.vulkan.device, semaphore, nil)
	}
	delete(t.views)
	t.views = nil
	delete(t.render_finished)
	t.render_finished = nil
	delete(t.images)
	t.images = nil
	if t.swapchain != {} {
		vk.DestroySwapchainKHR(BF_GPU_STATE.vulkan.device, t.swapchain, nil)
		t.swapchain = {}
	}
	t.extent = {}
}

@(private)
ui_target_create_swapchain :: proc(t: ^GPU_UI_Target) -> bool {
	device := BF_GPU_STATE.vulkan.physical_device
	capabilities, caps_ok := vulkan_query_surface_capabilities(device, t.surface)
	if !caps_ok {
		log.warn("[BF_GPU] popup: surface capabilities query failed")
		return false
	}

	// The popup shares the overlay pipeline, which was built for the main
	// swapchain format; require an exact match instead of building a second
	// pipeline per popup format.
	formats, formats_ok := vulkan_query_surface_formats(device, t.surface)
	if !formats_ok {
		log.warn("[BF_GPU] popup: no surface formats")
		return false
	}
	defer delete(formats)

	chosen := vk.SurfaceFormatKHR{}
	found := false
	for format in formats {
		if format.format == BF_GPU_STATE.vulkan.swapchain.format {
			chosen = format
			found = true
			break
		}
	}
	if !found {
		log.warnf("[BF_GPU] popup: surface does not support the main format %v", BF_GPU_STATE.vulkan.swapchain.format)
		return false
	}

	window := win_popup_sdl_window(t.window)
	pixel_w, pixel_h: i32
	if window == nil || !sdl.GetWindowSizeInPixels(window, &pixel_w, &pixel_h) do return false
	if pixel_w <= 0 || pixel_h <= 0 do return false

	extent := vulkan_choose_swapchain_extent(capabilities, u32(pixel_w), u32(pixel_h))
	if extent.width == 0 || extent.height == 0 do return false

	image_count := capabilities.minImageCount + 1
	if capabilities.maxImageCount > 0 && image_count > capabilities.maxImageCount {
		image_count = capabilities.maxImageCount
	}

	// DWM can only composite what the surface lets it. Prefer premultiplied
	// alpha (the UI shader writes premultiplied colours), then inheritance.
	composite_alpha := vk.CompositeAlphaFlagsKHR{.OPAQUE}
	alpha_fallback := true
	if .PRE_MULTIPLIED in capabilities.supportedCompositeAlpha {
		composite_alpha = {.PRE_MULTIPLIED}
		alpha_fallback = false
	} else if .INHERIT in capabilities.supportedCompositeAlpha {
		composite_alpha = {.INHERIT}
		alpha_fallback = false
	}
	if !POPUP_ALPHA_LOGGED {
		POPUP_ALPHA_LOGGED = true
		if alpha_fallback {
			log.info("[BF_GPU] popup: no non-opaque composite alpha; float glass falls back to opaque")
		} else {
			log.infof("[BF_GPU] popup: composite alpha %v", composite_alpha)
		}
	}

	queue_indices := [2]u32{BF_GPU_STATE.vulkan.queues.graphics, BF_GPU_STATE.vulkan.queues.present}
	create_info := vk.SwapchainCreateInfoKHR {
		sType            = .SWAPCHAIN_CREATE_INFO_KHR,
		surface          = t.surface,
		minImageCount    = image_count,
		imageFormat      = chosen.format,
		imageColorSpace  = chosen.colorSpace,
		imageExtent      = extent,
		imageArrayLayers = 1,
		imageUsage       = {.COLOR_ATTACHMENT},
		preTransform     = capabilities.currentTransform,
		compositeAlpha   = composite_alpha,
		presentMode      = .FIFO,
		clipped          = true,
	}
	if BF_GPU_STATE.vulkan.queues.graphics != BF_GPU_STATE.vulkan.queues.present {
		create_info.imageSharingMode      = .CONCURRENT
		create_info.queueFamilyIndexCount = 2
		create_info.pQueueFamilyIndices   = &queue_indices[0]
	} else {
		create_info.imageSharingMode = .EXCLUSIVE
	}

	if cast(rawptr)vk.CreateSwapchainKHR == nil {
		vk.load_proc_addresses_instance(BF_GPU_STATE.vulkan.instance)
	}
	if vk.CreateSwapchainKHR(BF_GPU_STATE.vulkan.device, &create_info, nil, &t.swapchain) != .SUCCESS {
		log.warn("[BF_GPU] popup: vkCreateSwapchainKHR failed")
		t.swapchain = {}
		return false
	}

	images := make([]vk.Image, image_count)
	if vk.GetSwapchainImagesKHR(BF_GPU_STATE.vulkan.device, t.swapchain, &image_count, nil) != .SUCCESS ||
	   image_count == 0 {
		delete(images)
		ui_target_destroy_swapchain(t)
		return false
	}
	images = images[:int(image_count)]
	if vk.GetSwapchainImagesKHR(
		BF_GPU_STATE.vulkan.device,
		t.swapchain,
		&image_count,
		raw_data(images),
	) != .SUCCESS {
		delete(images)
		ui_target_destroy_swapchain(t)
		return false
	}
	t.images = images
	t.extent = extent
	t.format = chosen.format

	t.views = make([]vk.ImageView, image_count)
	for image, i in t.images {
		view_info := vk.ImageViewCreateInfo {
			sType    = .IMAGE_VIEW_CREATE_INFO,
			image    = image,
			viewType = .D2,
			format   = t.format,
			components = vk.ComponentMapping {
				r = .IDENTITY,
				g = .IDENTITY,
				b = .IDENTITY,
				a = .IDENTITY,
			},
			subresourceRange = vk.ImageSubresourceRange {
				aspectMask     = {.COLOR},
				baseMipLevel   = 0,
				levelCount     = 1,
				baseArrayLayer = 0,
				layerCount     = 1,
			},
		}
		if vk.CreateImageView(BF_GPU_STATE.vulkan.device, &view_info, nil, &t.views[i]) != .SUCCESS {
			log.warn("[BF_GPU] popup: image view creation failed")
			ui_target_destroy_swapchain(t)
			return false
		}
	}

	// One render-finished semaphore per image, the same rule the main
	// swapchain follows.
	t.render_finished = make([]vk.Semaphore, image_count)
	semaphore_info := vk.SemaphoreCreateInfo{sType = .SEMAPHORE_CREATE_INFO}
	for i in 0 ..< image_count {
		if vk.CreateSemaphore(BF_GPU_STATE.vulkan.device, &semaphore_info, nil, &t.render_finished[i]) != .SUCCESS {
			ui_target_destroy_swapchain(t)
			return false
		}
	}

	// A new swapchain starts with undefined contents.
	t.dirty = true
	log.infof("[BF_GPU] popup swapchain: %dx%d images=%d", t.extent.width, t.extent.height, image_count)
	return true
}

@(private)
ui_target_recreate_swapchain :: proc(t: ^GPU_UI_Target) -> bool {
	if BF_GPU_STATE.vulkan.device == nil do return false
	// Destroying a swapchain while either queue may still reference it is
	// invalid; popup resizes are user-driven, so an idle device is fine.
	_ = vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)
	ui_target_destroy_swapchain(t)
	return ui_target_create_swapchain(t)
}

// ui_target_gpu_destroy releases every Vulkan object for one target. The CPU
// draw list and the window handle are left alone.
@(private)
ui_target_gpu_destroy :: proc(t: ^GPU_UI_Target) {
	if t == nil do return

	if BF_GPU_STATE.vulkan.device != nil {
		_ = vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)

		ui_destroy_buffer(&t.vertex_buffer)
		ui_destroy_buffer(&t.index_buffer)

		ui_target_destroy_swapchain(t)

		if t.command_pool != {} {
			vk.DestroyCommandPool(BF_GPU_STATE.vulkan.device, t.command_pool, nil)
		}
		if t.fence != {} {
			vk.DestroyFence(BF_GPU_STATE.vulkan.device, t.fence, nil)
		}
		if t.acquire != {} {
			vk.DestroySemaphore(BF_GPU_STATE.vulkan.device, t.acquire, nil)
		}
		if t.surface != {} {
			vk.DestroySurfaceKHR(BF_GPU_STATE.vulkan.instance, t.surface, nil)
		}
	}

	t.surface         = {}
	t.swapchain       = {}
	t.extent          = {}
	t.views           = nil
	t.images          = nil
	t.render_finished = nil
	t.acquire         = {}
	t.fence           = {}
	t.command_pool    = {}
	t.command_buffer  = {}
	t.vertex_buffer   = {}
	t.index_buffer    = {}
	t.buffer_revision = 0
	t.initialized     = false
}

// ui_target_upload refreshes the popup's host-visible buffers when its draw
// list changed.
@(private)
ui_target_upload :: proc(t: ^GPU_UI_Target) -> bool {
	if len(t.vertices) > 0 {
		bytes := len(t.vertices) * size_of(CoreUI.UI_Draw_Vertex)
		if !ui_ensure_buffer(&t.vertex_buffer, bytes, {.VERTEX_BUFFER}) do return false
		if t.vertex_buffer.revision != t.revision {
			mem.copy(t.vertex_buffer.mapped, raw_data(t.vertices), bytes)
			_ = vma.FlushAllocation(
				BF_GPU_STATE.vulkan.allocator,
				t.vertex_buffer.buffer.allocation,
				0,
				vk.DeviceSize(bytes),
			)
			t.vertex_buffer.revision = t.revision
		}
	}
	if len(t.indices) > 0 {
		bytes := len(t.indices) * size_of(u32)
		if !ui_ensure_buffer(&t.index_buffer, bytes, {.INDEX_BUFFER}) do return false
		if t.index_buffer.revision != t.revision {
			mem.copy(t.index_buffer.mapped, raw_data(t.indices), bytes)
			_ = vma.FlushAllocation(
				BF_GPU_STATE.vulkan.allocator,
				t.index_buffer.buffer.allocation,
				0,
				vk.DeviceSize(bytes),
			)
			t.index_buffer.revision = t.revision
		}
	}
	return true
}

@(private)
ui_target_record :: proc(t: ^GPU_UI_Target, image_index: u32) -> bool {
	cmd := t.command_buffer
	if !vulkan_begin_command_buffer(cmd) do return false

	// The window is fully cleared every frame, so the image can come from
	// UNDEFINED.
	ui_target_barrier(
		cmd,
		t.images[image_index],
		.UNDEFINED,
		.COLOR_ATTACHMENT_OPTIMAL,
		{.TOP_OF_PIPE},
		{.COLOR_ATTACHMENT_OUTPUT},
		{},
		{.COLOR_ATTACHMENT_WRITE},
	)

	attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = t.views[image_index],
		imageLayout = .COLOR_ATTACHMENT_OPTIMAL,
		loadOp      = .CLEAR,
		storeOp     = .STORE,
		// Fully transparent (premultiplied) lets DWM show the blur behind an
		// unpainted part of the float. A surface without a non-opaque composite
		// alpha ignores the alpha and shows black instead.
		clearValue  = vk.ClearValue{color = vk.ClearColorValue{float32 = {0.0, 0.0, 0.0, 0.0}}},
	}
	info := vk.RenderingInfo {
		sType                = .RENDERING_INFO,
		renderArea           = vk.Rect2D{offset = {0, 0}, extent = t.extent},
		layerCount           = 1,
		colorAttachmentCount = 1,
		pColorAttachments    = &attachment,
	}
	vk.CmdBeginRendering(cmd, &info)

	pipeline, layout := vulkan_pipeline_vk(UI_RENDER.pipeline)
	slot := int(BF_GPU_STATE.vulkan.frame_index)
	// A popup must never sample the main window's backdrop; it binds the
	// placeholder instead and the zero mip count makes the shader take the
	// flat-tint branch.
	backdrop_set := UI_RENDER.placeholder_set
	if backdrop_set == {} do backdrop_set = UI_RENDER.backdrop_sets[slot]
	if pipeline == {} || layout == {} || backdrop_set == {} ||
	   len(t.vertices) == 0 || len(t.indices) == 0 ||
	   t.vertex_buffer.buffer.buffer == {} || t.index_buffer.buffer.buffer == {} {
		// Nothing drawable (or no backdrop set to satisfy the pipeline layout).
		// Leave the cleared window visible.
		vk.CmdEndRendering(cmd)
		ui_target_barrier(
			cmd,
			t.images[image_index],
			.COLOR_ATTACHMENT_OPTIMAL,
			.PRESENT_SRC_KHR,
			{.COLOR_ATTACHMENT_OUTPUT},
			{.BOTTOM_OF_PIPE},
			{.COLOR_ATTACHMENT_WRITE},
			{},
		)
		return vulkan_end_command_buffer(cmd)
	}

	vulkan_cmd_bind_graphics(cmd, pipeline)

	viewport := vk.Viewport {
		x = 0, y = 0,
		width  = f32(t.extent.width),
		height = f32(t.extent.height),
		minDepth = 0, maxDepth = 1,
	}
	scissor := vk.Rect2D{offset = {0, 0}, extent = t.extent}
	vk.CmdSetViewport(cmd, 0, 1, &viewport)
	vk.CmdSetScissor(cmd, 0, 1, &scissor)

	pc := UI_Push_Constant {
		viewport      = {f32(t.extent.width), f32(t.extent.height)},
		// A popup has no scene behind it, so glass falls back to a flat tint
		// instead of sampling the main window's backdrop mip chain.
		backdrop_mips = 0,
	}
	vk.CmdPushConstants(cmd, layout, {.VERTEX, .FRAGMENT}, 0, u32(size_of(pc)), &pc)

	buffers := [1]vk.Buffer{t.vertex_buffer.buffer.buffer}
	offsets := [1]vk.DeviceSize{0}
	vk.CmdBindVertexBuffers(cmd, 0, 1, &buffers[0], &offsets[0])
	vk.CmdBindIndexBuffer(cmd, t.index_buffer.buffer.buffer, 0, .UINT32)

	for command in t.commands {
		if command.index_count == 0 do continue
		gpu_tex, found := UI_RENDER.textures[command.texture]
		if !found || gpu_tex.set == {} do continue
		sets := [2]vk.DescriptorSet{gpu_tex.set, backdrop_set}
		vulkan_descriptor_bind_classic_sets(cmd, .GRAPHICS, layout, 0, 2, &sets[0])
		vk.CmdDrawIndexed(cmd, command.index_count, 1, command.index_offset, 0, 0)
	}

	vk.CmdEndRendering(cmd)

	ui_target_barrier(
		cmd,
		t.images[image_index],
		.COLOR_ATTACHMENT_OPTIMAL,
		.PRESENT_SRC_KHR,
		{.COLOR_ATTACHMENT_OUTPUT},
		{.BOTTOM_OF_PIPE},
		{.COLOR_ATTACHMENT_WRITE},
		{},
	)
	return vulkan_end_command_buffer(cmd)
}

@(private)
ui_target_render :: proc(t: ^GPU_UI_Target) {
	if t.window == nil || BF_GPU_STATE.vulkan.device == nil do return
	if !t.dirty do return

	if !t.initialized {
		if !ui_target_ensure_sync(t) do return
		t.initialized = true
	}

	window := win_popup_sdl_window(t.window)
	pixel_w, pixel_h: i32
	if window == nil || !sdl.GetWindowSizeInPixels(window, &pixel_w, &pixel_h) do return
	if pixel_w <= 0 || pixel_h <= 0 do return

	if t.swapchain == {} ||
	   t.extent.width != u32(pixel_w) ||
	   t.extent.height != u32(pixel_h) {
		if !ui_target_recreate_swapchain(t) do return
	}
	if t.swapchain == {} do return

	// The frame-wide wait already ran, but a target can be new this frame.
	if vk.GetFenceStatus(BF_GPU_STATE.vulkan.device, t.fence) == .NOT_READY {
		_ = vk.WaitForFences(BF_GPU_STATE.vulkan.device, 1, &t.fence, true, ~u64(0))
	}

	image_index: u32
	acquire := vk.AcquireNextImageKHR(
		BF_GPU_STATE.vulkan.device,
		t.swapchain,
		0,
		t.acquire,
		{},
		&image_index,
	)
	if acquire == .ERROR_OUT_OF_DATE_KHR {
		_ = ui_target_recreate_swapchain(t)
		return
	}
	if acquire == .TIMEOUT || acquire == .NOT_READY do return
	if acquire != .SUCCESS && acquire != .SUBOPTIMAL_KHR {
		log.warnf("[BF_GPU] popup: acquire failed: %v", acquire)
		return
	}

	if !ui_target_upload(t) || !ui_target_record(t, image_index) {
		ui_target_gpu_destroy(t)
		return
	}

	wait_info := [1]vk.SemaphoreSubmitInfo {
		{
			sType     = .SEMAPHORE_SUBMIT_INFO,
			semaphore = t.acquire,
			value     = 0,
			stageMask = {.COLOR_ATTACHMENT_OUTPUT},
		},
	}
	signal_info := [1]vk.SemaphoreSubmitInfo {
		{
			sType     = .SEMAPHORE_SUBMIT_INFO,
			semaphore = t.render_finished[image_index],
			value     = 0,
			stageMask = {.ALL_COMMANDS},
		},
	}
	cmd_info := [1]vk.CommandBufferSubmitInfo {
		{
			sType         = .COMMAND_BUFFER_SUBMIT_INFO,
			commandBuffer = t.command_buffer,
		},
	}

	submit := vk.SubmitInfo2 {
		sType                    = .SUBMIT_INFO_2,
		waitSemaphoreInfoCount   = 1,
		pWaitSemaphoreInfos      = &wait_info[0],
		commandBufferInfoCount   = 1,
		pCommandBufferInfos      = &cmd_info[0],
		signalSemaphoreInfoCount = 1,
		pSignalSemaphoreInfos    = &signal_info[0],
	}

	if vk.ResetFences(BF_GPU_STATE.vulkan.device, 1, &t.fence) != .SUCCESS {
		return
	}
	if vk.QueueSubmit2(BF_GPU_STATE.vulkan.graphics_queue, 1, &submit, t.fence) != .SUCCESS {
		log.warn("[BF_GPU] popup: vkQueueSubmit2 failed")
		ui_target_gpu_destroy(t)
		return
	}

	present := vk.PresentInfoKHR {
		sType              = .PRESENT_INFO_KHR,
		waitSemaphoreCount = 1,
		pWaitSemaphores    = &signal_info[0].semaphore,
		swapchainCount     = 1,
		pSwapchains        = &t.swapchain,
		pImageIndices      = &image_index,
	}
	result := vk.QueuePresentKHR(BF_GPU_STATE.vulkan.present_queue, &present)
	if result == .ERROR_OUT_OF_DATE_KHR || result == .SUBOPTIMAL_KHR {
		// Recreate next frame, after the fence retires this submission.
		t.extent = {}
	} else if result != .SUCCESS {
		log.warnf("[BF_GPU] popup: present failed: %v", result)
		ui_target_gpu_destroy(t)
	} else {
		t.dirty = false
		t.presented_revision = t.revision
	}
}

// gpu_ui_targets_wait blocks until every in-flight popup submission finished.
// The main frame calls it before uploading atlas textures and recreating the
// backdrop, so a popup draw can never sample a texture being rewritten.
gpu_ui_targets_wait :: proc() {
	if GPU_UI_BLOCK == nil || BF_GPU_STATE.vulkan.device == nil do return
	for &t in GPU_UI_BLOCK.state.targets {
		if t.fence == {} do continue
		if vk.GetFenceStatus(BF_GPU_STATE.vulkan.device, t.fence) == .NOT_READY {
			_ = vk.WaitForFences(BF_GPU_STATE.vulkan.device, 1, &t.fence, true, ~u64(0))
		}
	}
}

// gpu_ui_present_targets draws and presents each torn-out panel after the
// main frame. No-op in capture / no-present probes.
gpu_ui_present_targets :: proc() {
	if GPU_UI_BLOCK == nil || BF_GPU_STATE.vulkan.device == nil do return
	if !UI_RENDER.initialized || UI_RENDER.pipeline == nil do return
	if capture_enabled() || render_probe_no_present() do return

	for &t in GPU_UI_BLOCK.state.targets {
		if !t.valid || t.window == nil || !t.dirty do continue
		ui_target_render(&t)
	}
}
