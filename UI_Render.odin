// Engine/src/Modules/BF_GPU/UI_Render.odin
//
// Vulkan overlay pass for the retained UI frame submitted through the
// "BF_GPU.UI" service (UI_Draw.odin). It loads the composited swapchain image,
// draws every UI command with the CalcUI SDF shader, and returns the image to
// PRESENT_SRC_KHR. Textures arrive as RGBA8 CPU buffers and are uploaded in
// vulkan_ui_prepare_frame; vertices and indices are per-frame-slot host-visible
// buffers copied in vulkan_ui_upload_frame.
package BF_GPU

import "core:log"
import "core:mem"
import "core:os"
import "core:strings"
import vk "vendor:vulkan"
import vma "../../dependencies/odin-vma"
import "../../Core"

import CoreUI "../../Core/UI"
UI_VERTEX_STRIDE :: u32(size_of(CoreUI.UI_Draw_Vertex))
// The descriptor pool starts with room for this many atlas textures plus the
// backdrop, layer and placeholder sets, and grows by doubling on demand.
UI_TEXTURE_POOL_INITIAL_SETS :: u32(64) + MAX_FRAMES_IN_FLIGHT + 2

UI_Push_Constant :: struct {
	viewport:      [2]f32,
	// backdrop_mips is the length of the mip chain the glass samples; the
	// fragment shader clamps its blur level to it. Zero disables glass blur.
	backdrop_mips: f32,
	_pad:          f32,
}
UI_PUSH_CONSTANT_SIZE :: u32(size_of(UI_Push_Constant))

UI_GPU_Texture :: struct {
	image:       Vulkan_Image,
	view:        vk.ImageView,
	set:         vk.DescriptorSet,
	revision:    u64,
	width:       i32,
	height:      i32,
	// initialized is false until a copy has been submitted; the first copy
	// must transition the image out of UNDEFINED.
	initialized: bool,
}

UI_GPU_Buffer :: struct {
	buffer:   Vulkan_Buffer,
	mapped:   rawptr,
	capacity: int,
	revision: u64,
}

// UI_External_Texture binds a renderer-owned image view as a UI texture id.
// Unlike UI_GPU_Texture the view/image belongs to its producer (a preview
// viewport target), so the UI overlay only owns the descriptor set.
UI_External_Texture :: struct {
	set:      vk.DescriptorSet,
	view:     vk.ImageView,
	width:    i32,
	height:   i32,
	revision: u64,
}

// UI_Backdrop is the blurred scene capture the glass shapes sample. Level 0
// is a half-resolution copy of the window and every level after it halves
// again, so a screen pixel maps to the same place at every level.
UI_Backdrop :: struct {
	image:       Vulkan_Image,
	view:        vk.ImageView,
	sampler:     vk.Sampler,
	mips:        u32,
	width:       u32,
	height:      u32,
	initialized: bool,
}

// UI_Layer is the retained offscreen UI target. The UI is replayed into it
// only when the submitted frame changes; every frame then blends it over the
// scene with one textured quad. Frames with glass replay just the glass
// rectangles into the layer against the live backdrop, keeping the rest
// retained.
UI_Layer :: struct {
	image:            Vulkan_Image,
	view:             vk.ImageView,
	set:              vk.DescriptorSet,
	width:            u32,
	height:           u32,
	painted_revision: u64,
	// content_bounds is the union of everything the layer has drawn since the
	// last full repaint; the composite scissors to it (plus the previous value,
	// so a UI that shrinks is still cleaned up).
	content_bounds:   [4]f32,
	has_bounds:       bool,
	initialized:      bool,
	// needs_full forces the next paint to clear and replay the whole layer.
	// A direct-path frame bypasses the layer, so the layer missed it.
	needs_full:       bool,
}

UI_Render_State :: struct {
	initialized:     bool,
	pipeline:        rawptr,
	vertex_shader:   rawptr,
	fragment_shader: rawptr,

	texture_layout:  vk.DescriptorSetLayout,
	descriptor_pool: vk.DescriptorPool,
	descriptor_pool_capacity: u32,
	// Live sets allocated from descriptor_pool. Tracked so the pool can grow
	// before a full pool makes vkAllocateDescriptorSets fail.
	descriptor_pool_used: u32,
	sampler:         vk.Sampler,

	vertex_buffers:  [MAX_FRAMES_IN_FLIGHT]UI_GPU_Buffer,
	index_buffers:   [MAX_FRAMES_IN_FLIGHT]UI_GPU_Buffer,

	textures:        map[u32]UI_GPU_Texture,
	external:        map[u32]UI_External_Texture,

	// Set 1 holds the blurred scene capture for glass, separate so the per-atlas
	// sets never need per-frame rewrites.
	backdrop_layout: vk.DescriptorSetLayout,
	backdrop_sets:   [MAX_FRAMES_IN_FLIGHT]vk.DescriptorSet,
	backdrop:        UI_Backdrop,

	// Set 1 placeholder for float windows: a 1x1 image bound when a popup must
	// not sample the main window's backdrop; the zero mip count makes the shader
	// take its flat-tint branch.
	placeholder_image: Vulkan_Image,
	placeholder_view:  vk.ImageView,
	placeholder_set:   vk.DescriptorSet,

	// Retained offscreen layer + its compositing pipeline.
	layer:                 UI_Layer,
	layer_pipeline:        rawptr,
	layer_vertex_shader:   rawptr,
	layer_fragment_shader: rawptr,
	layer_enabled:         bool,

	// ui_consumed is set when another pass already drew this frame's UI on top
	// of the swapchain (the post chain folds the overlay into the composite).
	// Reset in vulkan_ui_prepare_frame.
	ui_consumed:     bool,
}

@(private)
UI_RENDER: UI_Render_State

@(private)
ui_pool_note_freed :: proc(count: u32 = 1) {
	if UI_RENDER.descriptor_pool_used >= count {
		UI_RENDER.descriptor_pool_used -= count
	} else {
		UI_RENDER.descriptor_pool_used = 0
	}
}

// ui_descriptor_pool_create makes a pool sized for `capacity` single-image
// descriptor sets.
@(private)
ui_descriptor_pool_create :: proc(capacity: u32) -> (pool: vk.DescriptorPool, ok: bool) {
	pool_sizes := [1]vk.DescriptorPoolSize {
		{type = .COMBINED_IMAGE_SAMPLER, descriptorCount = capacity},
	}
	info := vk.DescriptorPoolCreateInfo {
		sType         = .DESCRIPTOR_POOL_CREATE_INFO,
		// Sets are freed individually when UI textures/layers are released.
		flags         = {.FREE_DESCRIPTOR_SET},
		maxSets       = capacity,
		poolSizeCount = 1,
		pPoolSizes    = &pool_sizes[0],
	}
	if vk.CreateDescriptorPool(BF_GPU_STATE.vulkan.device, &info, nil, &pool) != .SUCCESS {
		return {}, false
	}
	return pool, true
}

@(private)
ui_descriptor_set_allocate :: proc(
	pool: vk.DescriptorPool,
	layout: vk.DescriptorSetLayout,
) -> (set: vk.DescriptorSet, ok: bool) {
	layouts := [1]vk.DescriptorSetLayout{layout}
	info := vk.DescriptorSetAllocateInfo {
		sType              = .DESCRIPTOR_SET_ALLOCATE_INFO,
		descriptorPool     = pool,
		descriptorSetCount = 1,
		pSetLayouts        = &layouts[0],
	}
	if vk.AllocateDescriptorSets(BF_GPU_STATE.vulkan.device, &info, &set) != .SUCCESS {
		return {}, false
	}
	return set, true
}

@(private)
ui_descriptor_sets_fill :: proc(
	pool: vk.DescriptorPool,
	layout: vk.DescriptorSetLayout,
	out: []vk.DescriptorSet,
) -> bool {
	for i in 0 ..< len(out) {
		set, ok := ui_descriptor_set_allocate(pool, layout)
		if !ok do return false
		out[i] = set
	}
	return true
}

@(private)
ui_descriptor_set_write_sampler :: proc(set: vk.DescriptorSet, sampler: vk.Sampler, view: vk.ImageView) {
	info := vk.DescriptorImageInfo {
		sampler     = sampler,
		imageView   = view,
		imageLayout = .SHADER_READ_ONLY_OPTIMAL,
	}
	write := vk.WriteDescriptorSet {
		sType           = .WRITE_DESCRIPTOR_SET,
		dstSet          = set,
		dstBinding      = 0,
		descriptorType  = .COMBINED_IMAGE_SAMPLER,
		descriptorCount = 1,
		pImageInfo      = &info,
	}
	vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, 1, &write, 0, nil)
}

UI_Texture_Pool_Entry :: struct {
	id:       u32,
	set:      vk.DescriptorSet,
	external: bool,
}

// ui_descriptor_pool_grow replaces the pool with one large enough for every
// live set plus `min_capacity`, reallocating every live set against the same
// images and samplers. Growth is rare, so waiting for the device before
// dropping the old pool keeps in-flight command buffers valid.
@(private)
ui_descriptor_pool_grow :: proc(min_capacity: u32) -> bool {
	st := &UI_RENDER
	if st.descriptor_pool == {} do return false

	capacity := max(st.descriptor_pool_capacity * 2, max(min_capacity, UI_TEXTURE_POOL_INITIAL_SETS))
	pool, pool_ok := ui_descriptor_pool_create(capacity)
	if !pool_ok {
		log.warn("[BF_GPU/Vulkan] UI overlay: descriptor pool grow failed")
		return false
	}

	allocated: u32 = 0
	layer_set: vk.DescriptorSet
	if st.layer.view != {} {
		set, ok := ui_descriptor_set_allocate(pool, st.texture_layout)
		if !ok {
			vk.DestroyDescriptorPool(BF_GPU_STATE.vulkan.device, pool, nil)
			return false
		}
		ui_descriptor_set_write_sampler(set, st.sampler, st.layer.view)
		layer_set = set
		allocated += 1
	}

	backdrop_sets: [MAX_FRAMES_IN_FLIGHT]vk.DescriptorSet
	if st.backdrop.view != {} {
		for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
			set, ok := ui_descriptor_set_allocate(pool, st.backdrop_layout)
			if !ok {
				vk.DestroyDescriptorPool(BF_GPU_STATE.vulkan.device, pool, nil)
				return false
			}
			ui_descriptor_set_write_sampler(set, st.backdrop.sampler, st.backdrop.view)
			backdrop_sets[i] = set
			allocated += 1
		}
	}

	placeholder_set: vk.DescriptorSet
	if st.placeholder_view != {} {
		set, ok := ui_descriptor_set_allocate(pool, st.backdrop_layout)
		if !ok {
			vk.DestroyDescriptorPool(BF_GPU_STATE.vulkan.device, pool, nil)
			return false
		}
		ui_descriptor_set_write_sampler(set, st.sampler, st.placeholder_view)
		placeholder_set = set
		allocated += 1
	}

	entries: [dynamic]UI_Texture_Pool_Entry
	defer delete(entries)
	for id, &tex in st.textures {
		set, ok := ui_descriptor_set_allocate(pool, st.texture_layout)
		if !ok {
			vk.DestroyDescriptorPool(BF_GPU_STATE.vulkan.device, pool, nil)
			return false
		}
		ui_descriptor_set_write_sampler(set, st.sampler, tex.view)
		append(&entries, UI_Texture_Pool_Entry{id = id, set = set})
		allocated += 1
	}
	for id, &ext in st.external {
		set, ok := ui_descriptor_set_allocate(pool, st.texture_layout)
		if !ok {
			vk.DestroyDescriptorPool(BF_GPU_STATE.vulkan.device, pool, nil)
			return false
		}
		ui_descriptor_set_write_sampler(set, st.sampler, ext.view)
		append(&entries, UI_Texture_Pool_Entry{id = id, set = set, external = true})
		allocated += 1
	}

	_ = vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)
	old_pool := st.descriptor_pool
	st.descriptor_pool = pool
	st.descriptor_pool_capacity = capacity
	st.descriptor_pool_used = allocated
	if st.layer.view != {} do st.layer.set = layer_set
	if st.backdrop.view != {} do st.backdrop_sets = backdrop_sets
	if st.placeholder_view != {} do st.placeholder_set = placeholder_set
	for entry in entries {
		if entry.external {
			if ext, ok := st.external[entry.id]; ok {
				ext.set = entry.set
				st.external[entry.id] = ext
			}
		} else if tex, ok := st.textures[entry.id]; ok {
			tex.set = entry.set
			st.textures[entry.id] = tex
		}
	}
	vk.DestroyDescriptorPool(BF_GPU_STATE.vulkan.device, old_pool, nil)
	return true
}

// ui_allocate_descriptor_sets allocates `count` sets, growing the pool before
// an allocation would exceed its capacity so a full pool never reaches the
// Vulkan call site.
@(private)
ui_allocate_descriptor_sets :: proc(
	layout: vk.DescriptorSetLayout,
	out: []vk.DescriptorSet,
) -> bool {
	st := &UI_RENDER
	for i in 0 ..< len(out) do out[i] = {}

	needed := st.descriptor_pool_used + u32(len(out))
	if needed > st.descriptor_pool_capacity {
		if !ui_descriptor_pool_grow(needed) do return false
	}
	if ui_descriptor_sets_fill(st.descriptor_pool, layout, out) {
		st.descriptor_pool_used += u32(len(out))
		return true
	}
	for i in 0 ..< len(out) {
		if out[i] != {} {
			vk.FreeDescriptorSets(BF_GPU_STATE.vulkan.device, st.descriptor_pool, 1, &out[i])
			out[i] = {}
		}
	}

	// Capacity tracking can drift if a set was freed outside the helpers; grow
	// past the live count and retry once.
	if !ui_descriptor_pool_grow(needed + u32(len(out))) do return false
	if ui_descriptor_sets_fill(st.descriptor_pool, layout, out) {
		st.descriptor_pool_used += u32(len(out))
		return true
	}
	for i in 0 ..< len(out) {
		if out[i] != {} {
			vk.FreeDescriptorSets(BF_GPU_STATE.vulkan.device, st.descriptor_pool, 1, &out[i])
			out[i] = {}
		}
	}
	return false
}

// Retained layer

@(private)
ui_layer_destroy :: proc(st: ^UI_Render_State) {
	l := &st.layer
	if l.set != {} {
		sets := [1]vk.DescriptorSet{l.set}
		vk.FreeDescriptorSets(BF_GPU_STATE.vulkan.device, st.descriptor_pool, 1, &sets[0])
		ui_pool_note_freed()
		l.set = {}
	}
	if l.view != {} do vk.DestroyImageView(BF_GPU_STATE.vulkan.device, l.view, nil)
	if l.image.image != {} do vulkan_destroy_image_now(&l.image)
	l^ = {}
}

// ui_layer_ensure creates (or recreates) the offscreen UI target at the
// swapchain extent. Recreating discards the retained contents, so the next
// paint is a full repaint.
@(private)
ui_layer_ensure :: proc(st: ^UI_Render_State) -> bool {
	swap := &BF_GPU_STATE.vulkan.swapchain
	if swap.extent.width == 0 || swap.extent.height == 0 do return false
	if st.layer.image.image != {} && st.layer.width == swap.extent.width && st.layer.height == swap.extent.height {
		return true
	}
	ui_layer_destroy(st)

	format := vk_to_image_format(swap.format)
	desc := image_description_default(
		format,
		{width = swap.extent.width, height = swap.extent.height},
		{.Sampled, .Color_Attachment, .Transfer_Src},
	)
	desc.name = "UI.Layer"
	image, image_ok := vulkan_create_image(desc)
	if !image_ok {
		log.warn("[BF_GPU/Vulkan] UI layer: image creation failed")
		return false
	}

	view_desc := image_view_description_default(Gpu_Image_Handle(1), .View_2D, format)
	view, view_ok := vulkan_create_image_view_for_image(&image, view_desc)
	if !view_ok {
		log.warn("[BF_GPU/Vulkan] UI layer: image view creation failed")
		vulkan_destroy_image_now(&image)
		return false
	}

	sets: [1]vk.DescriptorSet
	if !ui_allocate_descriptor_sets(st.texture_layout, sets[:]) {
		log.warn("[BF_GPU/Vulkan] UI layer: descriptor set allocation failed")
		vk.DestroyImageView(BF_GPU_STATE.vulkan.device, view, nil)
		vulkan_destroy_image_now(&image)
		return false
	}
	set := sets[0]
	image_info := vk.DescriptorImageInfo {
		sampler     = st.sampler,
		imageView   = view,
		imageLayout = .SHADER_READ_ONLY_OPTIMAL,
	}
	write := vk.WriteDescriptorSet {
		sType           = .WRITE_DESCRIPTOR_SET,
		dstSet          = set,
		dstBinding      = 0,
		descriptorType  = .COMBINED_IMAGE_SAMPLER,
		descriptorCount = 1,
		pImageInfo      = &image_info,
	}
	vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, 1, &write, 0, nil)

	st.layer = UI_Layer {
		image  = image,
		view   = view,
		set    = set,
		width  = swap.extent.width,
		height = swap.extent.height,
	}
	return true
}

// ui_layer_glass_bounds unions every glass command's bounds, padded by
// `padding`, into one x/y/width/height rect.
@(private)
ui_layer_glass_bounds :: proc(cpu: ^GPU_UI_State, padding: f32) -> (rect: [4]f32, ok: bool) {
	x0, y0, x1, y1: f32
	for command in cpu.commands {
		if !command.glass || command.index_count == 0 do continue
		b := command.bounds
		if b[2] <= 0 || b[3] <= 0 do continue
		bx0 := b[0] - padding
		by0 := b[1] - padding
		bx1 := b[0] + b[2] + padding
		by1 := b[1] + b[3] + padding
		if !ok {
			x0, y0, x1, y1 = bx0, by0, bx1, by1
			ok = true
			continue
		}
		x0 = min(x0, bx0)
		y0 = min(y0, by0)
		x1 = max(x1, bx1)
		y1 = max(y1, by1)
	}
	if ok do rect = {x0, y0, x1 - x0, y1 - y0}
	return rect, ok
}

// ui_layer_repaint_rect resolves the pixel rect that has to be repainted for
// the pending frame, or false when the layer already holds it. A live glass
// frame always repaints the union of the glass rectangles so their backdrop
// sampling follows the scene.
@(private)
ui_layer_repaint_rect :: proc(
	st: ^UI_Render_State,
	cpu: ^GPU_UI_State,
	live_glass: bool,
) -> (rect: [4]f32, needed: bool) {
	l := &st.layer
	if !l.initialized || l.needs_full {
		return {0, 0, f32(l.width), f32(l.height)}, true
	}
	if !cpu.frame_partial {
		if cpu.frame_revision != l.painted_revision {
			return {0, 0, f32(l.width), f32(l.height)}, true
		}
	} else {
		x0 := max(cpu.frame_dirty[0], 0)
		y0 := max(cpu.frame_dirty[1], 0)
		x1 := min(cpu.frame_dirty[0] + cpu.frame_dirty[2], f32(l.width))
		y1 := min(cpu.frame_dirty[1] + cpu.frame_dirty[3], f32(l.height))
		if x1 > x0 && y1 > y0 {
			rect = {x0, y0, x1 - x0, y1 - y0}
			needed = true
		}
	}
	if live_glass {
		if glass, ok := ui_layer_glass_bounds(cpu, 2); ok {
			gx0 := max(glass[0], 0)
			gy0 := max(glass[1], 0)
			gx1 := min(glass[0] + glass[2], f32(l.width))
			gy1 := min(glass[1] + glass[3], f32(l.height))
			if gx1 > gx0 && gy1 > gy0 {
				glass = {gx0, gy0, gx1 - gx0, gy1 - gy0}
				if needed {
					x0 := min(rect[0], glass[0])
					y0 := min(rect[1], glass[1])
					x1 := max(rect[0] + rect[2], glass[0] + glass[2])
					y1 := max(rect[1] + rect[3], glass[1] + glass[3])
					rect = {x0, y0, x1 - x0, y1 - y0}
				} else {
					rect = glass
					needed = true
				}
			}
		}
	}
	return rect, needed
}

// ui_layer_bounds unions every command's bounds into one padded rect.
@(private)
ui_layer_bounds :: proc(cpu: ^GPU_UI_State, padding: f32) -> (bounds: [4]f32, ok: bool) {
	for command in cpu.commands {
		if command.index_count == 0 do continue
		b := command.bounds
		if !ok {
			bounds = {b[0], b[1], b[0] + b[2], b[1] + b[3]}
			ok = true
			continue
		}
		bounds[0] = min(bounds[0], b[0])
		bounds[1] = min(bounds[1], b[1])
		bounds[2] = max(bounds[2], b[0] + b[2])
		bounds[3] = max(bounds[3], b[1] + b[3])
	}
	if ok {
		bounds = {bounds[0] - padding, bounds[1] - padding, bounds[2] + padding, bounds[3] + padding}
	}
	return bounds, ok
}

// ui_texture_set resolves a UI command's texture id to its descriptor set,
// checking renderer-owned external textures as well as uploaded UI textures.
ui_texture_set :: proc(st: ^UI_Render_State, id: u32) -> (set: vk.DescriptorSet, ok: bool) {
	if id == 0 do return {}, false
	if ext, found := st.external[id]; found {
		if ext.set == {} do return {}, false
		return ext.set, true
	}
	if tex, found := st.textures[id]; found {
		if tex.set == {} do return {}, false
		return tex.set, true
	}
	return {}, false
}

// ui_layer_paint replays the retained frame into the layer when it changed.
// Returns false only when there is nothing at all to composite.
@(private)
ui_layer_paint :: proc(
	cmd: vk.CommandBuffer,
	st: ^UI_Render_State,
	cpu: ^GPU_UI_State,
	live_glass: bool,
) -> bool {
	l := &st.layer
	if l.image.image == {} do return false

	paint, needed := ui_layer_repaint_rect(st, cpu, live_glass)
	if needed {
		old_layout := vk.ImageLayout.SHADER_READ_ONLY_OPTIMAL
		if !l.initialized do old_layout = .UNDEFINED
		frame_recorder_image_barrier(
			cmd, l.image.image,
			{aspectMask = {.COLOR}, levelCount = 1, layerCount = 1},
			old_layout, .COLOR_ATTACHMENT_OPTIMAL,
			l.initialized ? vk.PipelineStageFlags2{.FRAGMENT_SHADER} : vk.PipelineStageFlags2{.TOP_OF_PIPE},
			l.initialized ? vk.AccessFlags2{.SHADER_READ} : vk.AccessFlags2{},
			{.COLOR_ATTACHMENT_OUTPUT}, {.COLOR_ATTACHMENT_READ, .COLOR_ATTACHMENT_WRITE},
		)

		extent := vk.Extent2D{l.width, l.height}
		repaint_rect := vk.Rect2D {
			offset = {i32(paint[0]), i32(paint[1])},
			extent = {u32(paint[2]), u32(paint[3])},
		}
		full := paint[0] == 0 && paint[1] == 0 && paint[2] >= f32(l.width) && paint[3] >= f32(l.height)

		attachment := vk.RenderingAttachmentInfo {
			sType       = .RENDERING_ATTACHMENT_INFO,
			imageView   = l.view,
			imageLayout = .COLOR_ATTACHMENT_OPTIMAL,
			loadOp      = full ? .CLEAR : .LOAD,
			storeOp     = .STORE,
			clearValue  = vk.ClearValue{color = vk.ClearColorValue{float32 = {0, 0, 0, 0}}},
		}
		info := vk.RenderingInfo {
			sType                = .RENDERING_INFO,
			renderArea           = vk.Rect2D{offset = {0, 0}, extent = extent},
			layerCount           = 1,
			colorAttachmentCount = 1,
			pColorAttachments    = &attachment,
		}
		vk.CmdBeginRendering(cmd, &info)

		if !full {
			// Only the dirty rectangle is cleared; the rest of the layer keeps
			// the previous frame's pixels.
			clear := vk.ClearAttachment {
				aspectMask      = {.COLOR},
				colorAttachment = 0,
				clearValue      = vk.ClearValue{color = vk.ClearColorValue{float32 = {0, 0, 0, 0}}},
			}
			clear_rect := vk.ClearRect {
				rect           = repaint_rect,
				baseArrayLayer = 0,
				layerCount     = 1,
			}
			vk.CmdClearAttachments(cmd, 1, &clear, 1, &clear_rect)
		}

		pipeline, layout := vulkan_pipeline_vk(st.pipeline)
		if pipeline == {} || layout == {} {
			vk.CmdEndRendering(cmd)
			return false
		}
		vulkan_cmd_bind_graphics(cmd, pipeline)

		viewport := vk.Viewport {
			x = 0, y = 0,
			width = f32(extent.width), height = f32(extent.height),
			minDepth = 0, maxDepth = 1,
		}
		vk.CmdSetViewport(cmd, 0, 1, &viewport)
		vk.CmdSetScissor(cmd, 0, 1, &repaint_rect)

		pc := UI_Push_Constant {
			viewport      = {f32(extent.width), f32(extent.height)},
			backdrop_mips = live_glass ? f32(st.backdrop.mips) : 0,
		}
		vk.CmdPushConstants(cmd, layout, {.VERTEX, .FRAGMENT}, 0, u32(size_of(pc)), &pc)

		slot := int(BF_GPU_STATE.vulkan.frame_index)
		vb := &st.vertex_buffers[slot]
		ib := &st.index_buffers[slot]
		if vb.buffer.buffer != {} && ib.buffer.buffer != {} {
			buffers := [1]vk.Buffer {vb.buffer.buffer}
			offsets := [1]vk.DeviceSize {0}
			vk.CmdBindVertexBuffers(cmd, 0, 1, &buffers[0], &offsets[0])
			vk.CmdBindIndexBuffer(cmd, ib.buffer.buffer, 0, .UINT32)
			for command in cpu.commands {
				if command.index_count == 0 do continue
				tex_set, found := ui_texture_set(st, command.texture)
				if !found do continue
				sets := [2]vk.DescriptorSet {tex_set, st.backdrop_sets[slot]}
				vulkan_descriptor_bind_classic_sets(cmd, .GRAPHICS, layout, 0, 2, &sets[0])
				vk.CmdDrawIndexed(cmd, command.index_count, 1, command.index_offset, 0, 0)
			}
		}
		vk.CmdEndRendering(cmd)

		frame_recorder_image_barrier(
			cmd, l.image.image,
			{aspectMask = {.COLOR}, levelCount = 1, layerCount = 1},
			.COLOR_ATTACHMENT_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL,
			{.COLOR_ATTACHMENT_OUTPUT}, {.COLOR_ATTACHMENT_WRITE},
			{.FRAGMENT_SHADER}, {.SHADER_READ},
		)

		// Grow the retained bounds; the previous extent stays in so a UI that
		// shrinks still gets its old pixels cleared.
		new_bounds, has := ui_layer_bounds(cpu, 2)
		if has {
			if l.has_bounds {
				new_bounds[0] = min(new_bounds[0], l.content_bounds[0])
				new_bounds[1] = min(new_bounds[1], l.content_bounds[1])
				new_bounds[2] = max(new_bounds[2], l.content_bounds[2])
				new_bounds[3] = max(new_bounds[3], l.content_bounds[3])
			}
			l.content_bounds = new_bounds
			l.has_bounds = true
		}
		l.initialized = true
		l.needs_full = false
		l.painted_revision = cpu.frame_revision
	}

	return l.has_bounds
}

// ui_layer_composite blends the retained layer over the target image, which is
// already in COLOR_ATTACHMENT_OPTIMAL and holds the composited scene.
@(private)
ui_layer_composite :: proc(cmd: vk.CommandBuffer, image_index: u32, st: ^UI_Render_State) {
	l := &st.layer
	if l.image.image == {} || !l.has_bounds do return

	pipeline, layout := vulkan_pipeline_vk(st.layer_pipeline)
	if pipeline == {} || layout == {} do return

	extent := BF_GPU_STATE.vulkan.swapchain.extent
	attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = BF_GPU_STATE.vulkan.swapchain.image_views[image_index],
		imageLayout = .COLOR_ATTACHMENT_OPTIMAL,
		loadOp      = .LOAD,
		storeOp     = .STORE,
	}
	info := vk.RenderingInfo {
		sType                = .RENDERING_INFO,
		renderArea           = vk.Rect2D{offset = {0, 0}, extent = extent},
		layerCount           = 1,
		colorAttachmentCount = 1,
		pColorAttachments    = &attachment,
	}
	vk.CmdBeginRendering(cmd, &info)
	vulkan_cmd_bind_graphics(cmd, pipeline)

	viewport := vk.Viewport {
		x = 0, y = 0,
		width = f32(extent.width), height = f32(extent.height),
		minDepth = 0, maxDepth = 1,
	}
	x0 := max(l.content_bounds[0], 0)
	y0 := max(l.content_bounds[1], 0)
	x1 := min(l.content_bounds[2], f32(extent.width))
	y1 := min(l.content_bounds[3], f32(extent.height))
	if x1 <= x0 || y1 <= y0 {
		vk.CmdEndRendering(cmd)
		return
	}
	scissor := vk.Rect2D {
		offset = {i32(x0), i32(y0)},
		extent = {u32(max(x1 - x0, 0)), u32(max(y1 - y0, 0))},
	}
	vk.CmdSetViewport(cmd, 0, 1, &viewport)
	vk.CmdSetScissor(cmd, 0, 1, &scissor)

	sets := [1]vk.DescriptorSet {l.set}
	vulkan_descriptor_bind_classic_sets(cmd, .GRAPHICS, layout, 0, 1, &sets[0])
	vk.CmdDraw(cmd, 3, 1, 0, 0)
	vk.CmdEndRendering(cmd)
}

// Backdrop capture (glass)

// ui_backdrop_destroy releases the capture image, sampler and descriptor sets.
@(private)
ui_backdrop_destroy :: proc(st: ^UI_Render_State) {
	bd := &st.backdrop
	if st.backdrop_sets[0] != {} {
		sets := st.backdrop_sets
		vk.FreeDescriptorSets(BF_GPU_STATE.vulkan.device, st.descriptor_pool, MAX_FRAMES_IN_FLIGHT, &sets[0])
		ui_pool_note_freed(MAX_FRAMES_IN_FLIGHT)
		st.backdrop_sets = {}
	}
	if bd.sampler != {} do vk.DestroySampler(BF_GPU_STATE.vulkan.device, bd.sampler, nil)
	if bd.view != {} do vk.DestroyImageView(BF_GPU_STATE.vulkan.device, bd.view, nil)
	if bd.image.image != {} do vulkan_destroy_image_now(&bd.image)
	bd^ = {}
}

// ui_backdrop_init_layout moves every mip of a fresh capture image into the
// sampled layout; the UI pipeline binds the backdrop set on every draw.
@(private)
ui_backdrop_init_layout :: proc(image: ^Vulkan_Image, mips: u32) -> bool {
	pool := vulkan_asset_upload_pool()
	if pool == {} do return false

	cmd: vk.CommandBuffer
	alloc_info := vk.CommandBufferAllocateInfo {
		sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
		commandPool        = pool,
		level              = .PRIMARY,
		commandBufferCount = 1,
	}
	if vk.AllocateCommandBuffers(BF_GPU_STATE.vulkan.device, &alloc_info, &cmd) != .SUCCESS {
		return false
	}
	defer vk.FreeCommandBuffers(BF_GPU_STATE.vulkan.device, pool, 1, &cmd)

	if !vulkan_begin_command_buffer(cmd) do return false
	// Initialise through GENERAL first: a direct UNDEFINED -> read-only transition
	// is flagged by best practices, and these images are not render targets.
	frame_recorder_image_barrier(
		cmd, image.image,
		{aspectMask = {.COLOR}, levelCount = mips, layerCount = 1},
		.UNDEFINED, .GENERAL,
		{.TOP_OF_PIPE}, {},
		{.FRAGMENT_SHADER}, {},
	)
	frame_recorder_image_barrier(
		cmd, image.image,
		{aspectMask = {.COLOR}, levelCount = mips, layerCount = 1},
		.GENERAL, .SHADER_READ_ONLY_OPTIMAL,
		{.FRAGMENT_SHADER}, {},
		{.FRAGMENT_SHADER}, {.SHADER_READ},
	)
	if !vulkan_end_command_buffer(cmd) do return false
	return vulkan_submit_graphics_and_wait(cmd)
}

// ui_backdrop_ensure creates the blurred scene capture so level 0 is half the
// swapchain extent. No-op while the size matches; recreates after a resize
// (which idles the device first).
@(private)
ui_backdrop_ensure :: proc(st: ^UI_Render_State) -> bool {
	swap := &BF_GPU_STATE.vulkan.swapchain
	if swap.extent.width == 0 || swap.extent.height == 0 do return false

	width := max(swap.extent.width / 2, 1)
	height := max(swap.extent.height / 2, 1)
	if st.backdrop.image.image != {} && st.backdrop.width == width && st.backdrop.height == height {
		return true
	}
	ui_backdrop_destroy(st)

	mips := vulkan_derive_mip_count(width, height)
	format := vk_to_image_format(swap.format)
	desc := image_description_default(
		format,
		{width = width, height = height},
		{.Sampled, .Transfer_Dst, .Transfer_Src},
	)
	desc.mip_count = mips
	desc.name = "UI.Backdrop"
	image, image_ok := vulkan_create_image(desc)
	if !image_ok {
		log.warn("[BF_GPU/Vulkan] UI backdrop: image creation failed")
		return false
	}

	view_desc := image_view_description_default(Gpu_Image_Handle(1), .View_2D, format)
	view_desc.mip_count = mips
	view, view_ok := vulkan_create_image_view_for_image(&image, view_desc)
	if !view_ok {
		log.warn("[BF_GPU/Vulkan] UI backdrop: image view creation failed")
		vulkan_destroy_image_now(&image)
		return false
	}

	sampler_info := vk.SamplerCreateInfo {
		sType        = .SAMPLER_CREATE_INFO,
		magFilter    = .LINEAR,
		minFilter    = .LINEAR,
		mipmapMode   = .LINEAR,
		addressModeU = .CLAMP_TO_EDGE,
		addressModeV = .CLAMP_TO_EDGE,
		addressModeW = .CLAMP_TO_EDGE,
		minLod       = 0,
		maxLod       = f32(mips - 1),
	}
	sampler: vk.Sampler
	if vk.CreateSampler(BF_GPU_STATE.vulkan.device, &sampler_info, nil, &sampler) != .SUCCESS {
		log.warn("[BF_GPU/Vulkan] UI backdrop: sampler creation failed")
		vk.DestroyImageView(BF_GPU_STATE.vulkan.device, view, nil)
		vulkan_destroy_image_now(&image)
		return false
	}

	sets: [MAX_FRAMES_IN_FLIGHT]vk.DescriptorSet
	if !ui_allocate_descriptor_sets(st.backdrop_layout, sets[:]) {
		log.warn("[BF_GPU/Vulkan] UI backdrop: descriptor set allocation failed")
		vk.DestroySampler(BF_GPU_STATE.vulkan.device, sampler, nil)
		vk.DestroyImageView(BF_GPU_STATE.vulkan.device, view, nil)
		vulkan_destroy_image_now(&image)
		return false
	}

	image_info := vk.DescriptorImageInfo {
		sampler     = sampler,
		imageView   = view,
		imageLayout = .SHADER_READ_ONLY_OPTIMAL,
	}
	writes: [MAX_FRAMES_IN_FLIGHT]vk.WriteDescriptorSet
	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		writes[i] = vk.WriteDescriptorSet {
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = sets[i],
			dstBinding      = 0,
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			descriptorCount = 1,
			pImageInfo      = &image_info,
		}
	}
	vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, MAX_FRAMES_IN_FLIGHT, &writes[0], 0, nil)

	st.backdrop_sets = sets
	st.backdrop = UI_Backdrop {
		image       = image,
		view        = view,
		sampler     = sampler,
		mips        = mips,
		width       = width,
		height      = height,
		// The image is already in the sampled layout below, so the capture
		// barrier may treat it as sampleable from the first use.
		initialized = true,
	}
	if !ui_backdrop_init_layout(&st.backdrop.image, mips) {
		// The layout is what the descriptor promises; without it the image must
		// not be sampled at all, so drop the whole capture.
		log.warn("[BF_GPU/Vulkan] UI backdrop: initial layout transition failed")
		ui_backdrop_destroy(st)
		return false
	}
	return true
}

// ui_placeholder_destroy releases the 1x1 set float windows bind instead of
// the main window's backdrop.
@(private)
ui_placeholder_destroy :: proc(st: ^UI_Render_State) {
	if st.placeholder_set != {} {
		sets := [1]vk.DescriptorSet{st.placeholder_set}
		vk.FreeDescriptorSets(BF_GPU_STATE.vulkan.device, st.descriptor_pool, 1, &sets[0])
		ui_pool_note_freed()
		st.placeholder_set = {}
	}
	if st.placeholder_view != {} do vk.DestroyImageView(BF_GPU_STATE.vulkan.device, st.placeholder_view, nil)
	if st.placeholder_image.image != {} do vulkan_destroy_image_now(&st.placeholder_image)
	st.placeholder_view = {}
}

// ui_placeholder_ensure creates a 1x1 sampled image and one descriptor set for
// it; a popup never samples it (backdrop_mips is 0), it exists so the overlay
// pipeline's set 1 is satisfied without pointing at the main capture.
@(private)
ui_placeholder_ensure :: proc(st: ^UI_Render_State) -> bool {
	if st.placeholder_set != {} do return true
	if BF_GPU_STATE.vulkan.device == nil do return false

	format := vk_to_image_format(BF_GPU_STATE.vulkan.swapchain.format)
	desc := image_description_default(format, {width = 1, height = 1}, {.Sampled, .Transfer_Dst})
	desc.name = "UI.Placeholder"
	image, image_ok := vulkan_create_image(desc)
	if !image_ok do return false

	view_desc := image_view_description_default(Gpu_Image_Handle(1), .View_2D, format)
	view, view_ok := vulkan_create_image_view_for_image(&image, view_desc)
	if !view_ok {
		vulkan_destroy_image_now(&image)
		return false
	}

	sets: [1]vk.DescriptorSet
	if !ui_allocate_descriptor_sets(st.backdrop_layout, sets[:]) {
		vk.DestroyImageView(BF_GPU_STATE.vulkan.device, view, nil)
		vulkan_destroy_image_now(&image)
		return false
	}
	set := sets[0]

	image_info := vk.DescriptorImageInfo {
		sampler     = st.sampler,
		imageView   = view,
		imageLayout = .SHADER_READ_ONLY_OPTIMAL,
	}
	write := vk.WriteDescriptorSet {
		sType           = .WRITE_DESCRIPTOR_SET,
		dstSet          = set,
		dstBinding      = 0,
		descriptorType  = .COMBINED_IMAGE_SAMPLER,
		descriptorCount = 1,
		pImageInfo      = &image_info,
	}
	vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, 1, &write, 0, nil)

	if !ui_backdrop_init_layout(&image, 1) {
		sets := [1]vk.DescriptorSet{set}
		vk.FreeDescriptorSets(BF_GPU_STATE.vulkan.device, st.descriptor_pool, 1, &sets[0])
		ui_pool_note_freed()
		vk.DestroyImageView(BF_GPU_STATE.vulkan.device, view, nil)
		vulkan_destroy_image_now(&image)
		return false
	}

	st.placeholder_image = image
	st.placeholder_view  = view
	st.placeholder_set   = set
	return true
}

// Init / shutdown

vulkan_ui_init :: proc() -> bool {
	st := &UI_RENDER
	if st.initialized do return true
	if BF_GPU_STATE.vulkan.device == nil || !vulkan_traditional_initialized() do return false

	vert := vulkan_backend_compile_shader_impl(
		strings.clone_to_cstring("Passes/UI/ui.vert", context.temp_allocator),
		strings.clone_to_cstring("vertex", context.temp_allocator),
	)
	if vert == nil {
		log.warn("[BF_GPU/Vulkan] UI overlay: ui.vert compile failed")
		return false
	}
	frag := vulkan_backend_compile_shader_impl(
		strings.clone_to_cstring("Passes/UI/ui.frag", context.temp_allocator),
		strings.clone_to_cstring("fragment", context.temp_allocator),
	)
	if frag == nil {
		log.warn("[BF_GPU/Vulkan] UI overlay: ui.frag compile failed")
		vulkan_backend_destroy_shader_impl(vert)
		return false
	}

	binding := vk.DescriptorSetLayoutBinding {
		binding         = 0,
		descriptorType  = .COMBINED_IMAGE_SAMPLER,
		descriptorCount = 1,
		stageFlags      = {.FRAGMENT},
	}
	layout_info := vk.DescriptorSetLayoutCreateInfo {
		sType        = .DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		bindingCount = 1,
		pBindings    = &binding,
	}
	if vk.CreateDescriptorSetLayout(BF_GPU_STATE.vulkan.device, &layout_info, nil, &st.texture_layout) != .SUCCESS {
		log.warn("[BF_GPU/Vulkan] UI overlay: descriptor set layout failed")
		vulkan_backend_destroy_shader_impl(frag)
		vulkan_backend_destroy_shader_impl(vert)
		return false
	}

	// Set 1: the backdrop capture. Same binding shape as the atlas set.
	backdrop_binding := vk.DescriptorSetLayoutBinding {
		binding         = 0,
		descriptorType  = .COMBINED_IMAGE_SAMPLER,
		descriptorCount = 1,
		stageFlags      = {.FRAGMENT},
	}
	backdrop_layout_info := vk.DescriptorSetLayoutCreateInfo {
		sType        = .DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		bindingCount = 1,
		pBindings    = &backdrop_binding,
	}
	if vk.CreateDescriptorSetLayout(BF_GPU_STATE.vulkan.device, &backdrop_layout_info, nil, &st.backdrop_layout) != .SUCCESS {
		log.warn("[BF_GPU/Vulkan] UI overlay: backdrop layout failed")
		vk.DestroyDescriptorSetLayout(BF_GPU_STATE.vulkan.device, st.texture_layout, nil)
		vulkan_backend_destroy_shader_impl(frag)
		vulkan_backend_destroy_shader_impl(vert)
		return false
	}

	// One set per atlas texture, one backdrop set per frame in flight, the
	// retained layer's set and the 1x1 float placeholder. The pool grows by
	// doubling when more atlas pages arrive.
	pool, pool_ok := ui_descriptor_pool_create(UI_TEXTURE_POOL_INITIAL_SETS)
	if !pool_ok {
		log.warn("[BF_GPU/Vulkan] UI overlay: descriptor pool failed")
		vk.DestroyDescriptorSetLayout(BF_GPU_STATE.vulkan.device, st.texture_layout, nil)
		vulkan_backend_destroy_shader_impl(frag)
		vulkan_backend_destroy_shader_impl(vert)
		return false
	}
	st.descriptor_pool = pool
	st.descriptor_pool_capacity = UI_TEXTURE_POOL_INITIAL_SETS

	sampler_info := vk.SamplerCreateInfo {
		sType        = .SAMPLER_CREATE_INFO,
		magFilter    = .LINEAR,
		minFilter    = .LINEAR,
		mipmapMode   = .NEAREST,
		addressModeU = .CLAMP_TO_EDGE,
		addressModeV = .CLAMP_TO_EDGE,
		addressModeW = .CLAMP_TO_EDGE,
		maxLod       = 0,
	}
	if vk.CreateSampler(BF_GPU_STATE.vulkan.device, &sampler_info, nil, &st.sampler) != .SUCCESS {
		log.warn("[BF_GPU/Vulkan] UI overlay: sampler failed")
		vk.DestroyDescriptorPool(BF_GPU_STATE.vulkan.device, st.descriptor_pool, nil)
		vk.DestroyDescriptorSetLayout(BF_GPU_STATE.vulkan.device, st.texture_layout, nil)
		vulkan_backend_destroy_shader_impl(frag)
		vulkan_backend_destroy_shader_impl(vert)
		return false
	}

	bindings := [1]vk.VertexInputBindingDescription {
		{binding = 0, stride = UI_VERTEX_STRIDE, inputRate = .VERTEX},
	}
	attributes := [8]vk.VertexInputAttributeDescription {
		{location = 0, binding = 0, format = .R32G32_SFLOAT,       offset = u32(offset_of(CoreUI.UI_Draw_Vertex, pos))},
		{location = 1, binding = 0, format = .R16G16_UNORM,        offset = u32(offset_of(CoreUI.UI_Draw_Vertex, uv))},
		{location = 2, binding = 0, format = .R8G8B8A8_UNORM,      offset = u32(offset_of(CoreUI.UI_Draw_Vertex, colour))},
		{location = 3, binding = 0, format = .R32G32B32A32_SFLOAT, offset = u32(offset_of(CoreUI.UI_Draw_Vertex, shape))},
		{location = 4, binding = 0, format = .R32G32_SFLOAT,       offset = u32(offset_of(CoreUI.UI_Draw_Vertex, local))},
		{location = 5, binding = 0, format = .R16G16B16A16_UNORM,  offset = u32(offset_of(CoreUI.UI_Draw_Vertex, corners))},
		{location = 6, binding = 0, format = .R16G16B16A16_SNORM,  offset = u32(offset_of(CoreUI.UI_Draw_Vertex, border))},
		{location = 7, binding = 0, format = .R32_SFLOAT,          offset = u32(offset_of(CoreUI.UI_Draw_Vertex, opacity))},
	}

	set_layouts := [2]vk.DescriptorSetLayout {st.texture_layout, st.backdrop_layout}
	formats := [1]vk.Format {BF_GPU_STATE.vulkan.swapchain.format}
	desc := Graphics_Pipeline_Description {
		name                   = "BF_GPU.UI",
		vertex_shader          = vert,
		fragment_shader        = frag,
		push_constant_size     = UI_PUSH_CONSTANT_SIZE,
		descriptor_set_layouts = set_layouts[:],
		color_formats          = formats[:],
		depth_format           = .UNDEFINED,
		depth_test             = false,
		depth_write            = false,
		cull_mode              = {},
		front_face             = .CLOCKWISE,
		samples                = 1,
		blend_enable           = true,
		vertex_bindings        = bindings[:],
		vertex_attributes      = attributes[:],
		uses_classic_sets      = true,
	}
	st.pipeline = vulkan_create_graphics_pipeline(&desc)
	if st.pipeline == nil {
		log.warn("[BF_GPU/Vulkan] UI overlay: pipeline creation failed")
		vk.DestroySampler(BF_GPU_STATE.vulkan.device, st.sampler, nil)
		vk.DestroyDescriptorPool(BF_GPU_STATE.vulkan.device, st.descriptor_pool, nil)
		vk.DestroyDescriptorSetLayout(BF_GPU_STATE.vulkan.device, st.texture_layout, nil)
		vulkan_backend_destroy_shader_impl(frag)
		vulkan_backend_destroy_shader_impl(vert)
		st.sampler = {}
		st.descriptor_pool = {}
		st.texture_layout = {}
		return false
	}

	st.vertex_shader = vert
	st.fragment_shader = frag
	st.textures = make(map[u32]UI_GPU_Texture)
	st.external = make(map[u32]UI_External_Texture)
	st.initialized = true

	// Retained layer + its compositing pipeline. Both are optional: without
	// them the overlay draws straight into the swapchain every frame.
	st.layer_enabled = true
	if env := os.get_env_alloc("BF_UI_LAYER", context.temp_allocator); env == "0" {
		st.layer_enabled = false
	}
	if st.layer_enabled {
		layer_vert := vulkan_backend_compile_shader_impl(
			strings.clone_to_cstring("Passes/UI/ui_layer.vert", context.temp_allocator),
			strings.clone_to_cstring("vertex", context.temp_allocator),
		)
		layer_frag := vulkan_backend_compile_shader_impl(
			strings.clone_to_cstring("Passes/UI/ui_layer.frag", context.temp_allocator),
			strings.clone_to_cstring("fragment", context.temp_allocator),
		)
		if layer_vert == nil || layer_frag == nil {
			log.warn("[BF_GPU/Vulkan] UI layer: shader compile failed; drawing directly")
			st.layer_enabled = false
			if layer_vert != nil do vulkan_backend_destroy_shader_impl(layer_vert)
			if layer_frag != nil do vulkan_backend_destroy_shader_impl(layer_frag)
		} else {
			layer_formats := [1]vk.Format {BF_GPU_STATE.vulkan.swapchain.format}
			layer_layouts := [1]vk.DescriptorSetLayout {st.texture_layout}
			layer_desc := Graphics_Pipeline_Description {
				name                   = "BF_GPU.UI.Layer",
				vertex_shader          = layer_vert,
				fragment_shader        = layer_frag,
				push_constant_size     = 0,
				descriptor_set_layouts = layer_layouts[:],
				color_formats          = layer_formats[:],
				depth_format           = .UNDEFINED,
				depth_test             = false,
				depth_write            = false,
				cull_mode              = {},
				front_face             = .CLOCKWISE,
				samples                = 1,
				blend_enable           = true,
				uses_classic_sets      = true,
			}
			st.layer_pipeline = vulkan_create_graphics_pipeline(&layer_desc)
			if st.layer_pipeline == nil {
				log.warn("[BF_GPU/Vulkan] UI layer: pipeline creation failed; drawing directly")
				st.layer_enabled = false
				vulkan_backend_destroy_shader_impl(layer_frag)
				vulkan_backend_destroy_shader_impl(layer_vert)
			} else {
				st.layer_vertex_shader = layer_vert
				st.layer_fragment_shader = layer_frag
			}
		}
	}

	if !ui_backdrop_ensure(st) {
		log.warn("[BF_GPU/Vulkan] UI overlay: backdrop capture unavailable, glass will be opaque")
	}
	if !ui_placeholder_ensure(st) {
		log.warn("[BF_GPU/Vulkan] UI overlay: float placeholder set unavailable")
	}
	log.info("[BF_GPU/Vulkan] UI overlay ready")
	return true
}

vulkan_ui_shutdown :: proc() {
	st := &UI_RENDER
	if !st.initialized do return

	for _, &tex in st.textures {
		ui_destroy_gpu_texture(&tex)
	}
	delete(st.textures)
	for _, &ext in st.external {
		ui_destroy_external_texture(&ext)
	}
	delete(st.external)

	for slot in 0 ..< MAX_FRAMES_IN_FLIGHT {
		ui_destroy_buffer(&st.vertex_buffers[slot])
		ui_destroy_buffer(&st.index_buffers[slot])
	}

	if st.pipeline != nil do vulkan_backend_destroy_pipeline_impl(st.pipeline)
	if st.layer_pipeline != nil do vulkan_backend_destroy_pipeline_impl(st.layer_pipeline)
	if st.layer_fragment_shader != nil do vulkan_backend_destroy_shader_impl(st.layer_fragment_shader)
	if st.layer_vertex_shader != nil do vulkan_backend_destroy_shader_impl(st.layer_vertex_shader)
	if st.fragment_shader != nil do vulkan_backend_destroy_shader_impl(st.fragment_shader)
	if st.vertex_shader != nil do vulkan_backend_destroy_shader_impl(st.vertex_shader)
	ui_layer_destroy(st)
	ui_backdrop_destroy(st)
	ui_placeholder_destroy(st)
	if st.sampler != {} do vk.DestroySampler(BF_GPU_STATE.vulkan.device, st.sampler, nil)
	if st.backdrop_layout != {} do vk.DestroyDescriptorSetLayout(BF_GPU_STATE.vulkan.device, st.backdrop_layout, nil)
	if st.descriptor_pool != {} do vk.DestroyDescriptorPool(BF_GPU_STATE.vulkan.device, st.descriptor_pool, nil)
	if st.texture_layout != {} do vk.DestroyDescriptorSetLayout(BF_GPU_STATE.vulkan.device, st.texture_layout, nil)

	st^ = {}
}

// Texture upload

ui_destroy_gpu_texture :: proc(tex: ^UI_GPU_Texture) {
	if tex == nil do return
	if tex.set != {} {
		vk.FreeDescriptorSets(BF_GPU_STATE.vulkan.device, UI_RENDER.descriptor_pool, 1, &tex.set)
		ui_pool_note_freed()
	}
	if tex.view != {} {
		vk.DestroyImageView(BF_GPU_STATE.vulkan.device, tex.view, nil)
	}
	vulkan_destroy_image_now(&tex.image)
	tex^ = {}
}

ui_destroy_external_texture :: proc(ext: ^UI_External_Texture) {
	if ext == nil do return
	if ext.set != {} {
		vk.FreeDescriptorSets(BF_GPU_STATE.vulkan.device, UI_RENDER.descriptor_pool, 1, &ext.set)
		ui_pool_note_freed()
	}
	// The view belongs to the preview target producer, not the UI overlay.
	ext^ = {}
}

ui_destroy_buffer :: proc(buf: ^UI_GPU_Buffer) {
	if buf == nil do return
	if buf.mapped != nil && buf.buffer.allocation != nil {
		vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, buf.buffer.allocation)
	}
	vulkan_destroy_buffer_now(&buf.buffer)
	buf^ = {}
}

ui_ensure_buffer :: proc(buf: ^UI_GPU_Buffer, required: int, usage: vk.BufferUsageFlags) -> bool {
	if required <= 0 do return true
	if buf.buffer.buffer != {} && buf.capacity >= required do return true

	previous := buf.capacity
	ui_destroy_buffer(buf)
	capacity := max(previous * 2, 64 * 1024)
	for capacity < required do capacity *= 2
	created, ok := vulkan_create_buffer(vk.DeviceSize(capacity), usage, .CPU_TO_GPU)
	if !ok do return false

	mapped: rawptr
	if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, created.allocation, &mapped) != .SUCCESS {
		vulkan_destroy_buffer_now(&created)
		return false
	}
	buf.buffer = created
	buf.mapped = mapped
	buf.capacity = capacity
	buf.revision = 0
	return true
}

// ui_ensure_texture returns the GPU texture for `id`, creating the image,
// view and descriptor set when it is missing or its size changed. `fresh` is
// true when the image still needs its first transition out of UNDEFINED.
ui_ensure_texture :: proc(id: u32, width, height: i32) -> (gpu: UI_GPU_Texture, fresh: bool) {
	st := &UI_RENDER
	if existing, ok := st.textures[id]; ok {
		if existing.width == width && existing.height == height {
			return existing, !existing.initialized
		}
		ui_destroy_gpu_texture(&existing)
		delete_key(&st.textures, id)
	}

	desc := image_description_default(
		.R8G8B8A8_Unorm,
		{width = u32(width), height = u32(height)},
		{.Sampled, .Transfer_Dst},
	)
	desc.name = "UI.Texture"
	image, created := vulkan_create_image(desc)
	if !created {
		log.warn("[BF_GPU/Vulkan] UI texture: image creation failed")
		return {}, false
	}

	view_desc := image_view_description_default(Gpu_Image_Handle(1), .View_2D, .R8G8B8A8_Unorm)
	view, view_ok := vulkan_create_image_view_for_image(&image, view_desc)
	if !view_ok {
		log.warn("[BF_GPU/Vulkan] UI texture: image view creation failed")
		vulkan_destroy_image_now(&image)
		return {}, false
	}

	sets: [1]vk.DescriptorSet
	if !ui_allocate_descriptor_sets(st.texture_layout, sets[:]) {
		log.warn("[BF_GPU/Vulkan] UI texture: descriptor set allocation failed")
		vk.DestroyImageView(BF_GPU_STATE.vulkan.device, view, nil)
		vulkan_destroy_image_now(&image)
		return {}, false
	}
	set := sets[0]

	image_info := vk.DescriptorImageInfo {
		sampler     = st.sampler,
		imageView   = view,
		imageLayout = .SHADER_READ_ONLY_OPTIMAL,
	}
	write := vk.WriteDescriptorSet {
		sType           = .WRITE_DESCRIPTOR_SET,
		dstSet          = set,
		dstBinding      = 0,
		dstArrayElement = 0,
		descriptorType  = .COMBINED_IMAGE_SAMPLER,
		descriptorCount = 1,
		pImageInfo      = &image_info,
	}
	vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, 1, &write, 0, nil)

	gpu = UI_GPU_Texture {
		image    = image,
		view     = view,
		set      = set,
		width    = width,
		height   = height,
	}
	return gpu, true
}

@(private)
UI_Staged :: struct {
	id:         u32,
	buffer:     vk.Buffer,
	allocation: vma.Allocation,
}

// ui_record_upload records one staged copy into the texture. A first copy
// transitions out of UNDEFINED; later copies round-trip through TRANSFER_DST.
ui_record_upload :: proc(
	cmd: vk.CommandBuffer,
	gpu: ^UI_GPU_Texture,
	staging: vk.Buffer,
	upload: GPU_UI_Pending_Upload,
	fresh: bool,
	cross_queue: bool,
) {
	src_stage: vk.PipelineStageFlags2
	if fresh {
		src_stage = {.TOP_OF_PIPE}
	} else if !cross_queue {
		src_stage = {.FRAGMENT_SHADER}
	}
	old_layout := fresh ? vk.ImageLayout.UNDEFINED : vk.ImageLayout.SHADER_READ_ONLY_OPTIMAL

	vulkan_image_barrier(
		cmd,
		gpu.image.image,
		src_stage,
		{},
		{.COPY},
		{.TRANSFER_WRITE},
		old_layout,
		.TRANSFER_DST_OPTIMAL,
	)

	region := vk.BufferImageCopy {
		imageSubresource = {aspectMask = {.COLOR}, mipLevel = 0, baseArrayLayer = 0, layerCount = 1},
		imageOffset      = {upload.x, upload.y, 0},
		imageExtent      = {u32(upload.width), u32(upload.height), 1},
	}
	vk.CmdCopyBufferToImage(cmd, staging, gpu.image.image, .TRANSFER_DST_OPTIMAL, 1, &region)

	dst_stage: vk.PipelineStageFlags2 = {.FRAGMENT_SHADER}
	dst_access: vk.AccessFlags2 = {.SHADER_READ}
	if cross_queue {
		// A transfer-only queue cannot name graphics stages; the graphics
		// queue's wait on the transfer timeline provides the read visibility.
		dst_stage = {.TRANSFER}
		dst_access = {}
	}
	vulkan_image_barrier(
		cmd,
		gpu.image.image,
		{.COPY},
		{.TRANSFER_WRITE},
		dst_stage,
		dst_access,
		.TRANSFER_DST_OPTIMAL,
		.SHADER_READ_ONLY_OPTIMAL,
	)
}

// vulkan_ui_prepare_uploads records every pending upload into `cmd`.
vulkan_ui_prepare_uploads :: proc(
	cmd: vk.CommandBuffer,
	cross_queue: bool,
	staged: ^[dynamic]UI_Staged,
) {
	st := &UI_RENDER
	cpu := &GPU_UI_BLOCK.state

	for upload in cpu.pending {
		tex, ok := cpu.textures[upload.id]
		if !ok do continue

		gpu, fresh := ui_ensure_texture(upload.id, tex.width, tex.height)
		if gpu.image.image == {} do continue

		staging, staging_alloc, staging_ok := vulkan_create_asset_staging_buffer(
			raw_data(upload.pixels),
			u64(len(upload.pixels)),
		)
		if !staging_ok do continue

		ui_record_upload(cmd, &gpu, staging, upload, fresh, cross_queue)

		// Optimistically mark it initialized for the rest of this batch; a
		// failed submit resets the touched textures below.
		gpu.initialized = true
		st.textures[upload.id] = gpu
		append(staged, UI_Staged{id = upload.id, buffer = staging, allocation = staging_alloc})
	}
}

@(private)
ui_reset_initialized :: proc(staged: ^[dynamic]UI_Staged) {
	st := &UI_RENDER
	for entry in staged^ {
		if gpu, ok := st.textures[entry.id]; ok {
			gpu.initialized = false
			st.textures[entry.id] = gpu
		}
	}
}

@(private)
ui_clear_pending :: proc(cpu: ^GPU_UI_State) {
	for &upload in cpu.pending {
		delete(upload.pixels, cpu.allocator)
	}
	clear(&cpu.pending)
}

// vulkan_ui_prepare_async records the pending uploads on the dedicated
// transfer queue and submits without a host wait.
vulkan_ui_prepare_async :: proc(cpu: ^GPU_UI_State) -> bool {
	cmd, slot, begin_ok := vulkan_asset_transfer_begin_wait()
	if !begin_ok do return false

	staged: [dynamic]UI_Staged
	defer delete(staged)
	vulkan_ui_prepare_uploads(cmd, true, &staged)

	if !vulkan_asset_transfer_end(cmd, slot) {
		for entry in staged {
			vulkan_destroy_staging_buffer(entry.buffer, entry.allocation)
		}
		ui_reset_initialized(&staged)
		return false
	}

	for entry in staged {
		vulkan_asset_staging_defer(entry.buffer, entry.allocation, 0)
	}
	ui_clear_pending(cpu)
	return true
}

// vulkan_ui_prepare_blocking records the pending uploads on one graphics
// command buffer and waits once for all of them.
vulkan_ui_prepare_blocking :: proc(cpu: ^GPU_UI_State) -> bool {
	pool := vulkan_asset_upload_pool()
	if pool == {} do return false

	cmd: vk.CommandBuffer
	alloc_info := vk.CommandBufferAllocateInfo {
		sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
		commandPool        = pool,
		level              = .PRIMARY,
		commandBufferCount = 1,
	}
	if vk.AllocateCommandBuffers(BF_GPU_STATE.vulkan.device, &alloc_info, &cmd) != .SUCCESS {
		return false
	}
	defer vk.FreeCommandBuffers(BF_GPU_STATE.vulkan.device, pool, 1, &cmd)

	if !vulkan_begin_command_buffer(cmd) do return false

	staged: [dynamic]UI_Staged
	defer delete(staged)
	vulkan_ui_prepare_uploads(cmd, false, &staged)

	if !vulkan_end_command_buffer(cmd) || !vulkan_submit_graphics_and_wait(cmd) {
		for entry in staged {
			vulkan_destroy_staging_buffer(entry.buffer, entry.allocation)
		}
		ui_reset_initialized(&staged)
		return false
	}

	for entry in staged {
		vulkan_destroy_staging_buffer(entry.buffer, entry.allocation)
	}
	ui_clear_pending(cpu)
	return true
}

// ui_prepare_external_textures reconciles renderer-owned external textures
// (preview viewports) with the ids the UI bound. The producer supplies the
// image view and a revision that changes when its target is recreated.
@(private)
ui_prepare_external_textures :: proc(st: ^UI_Render_State, cpu: ^GPU_UI_State) {
	// Drop mappings the UI unbound or the producer stopped offering.
	removed: [dynamic]u32
	defer delete(removed)
	for id in st.external {
		if _, ok := cpu.external_textures[id]; !ok do append(&removed, id)
	}
	for id in removed {
		if ext, ok := st.external[id]; ok {
			ui_destroy_external_texture(&ext)
			delete_key(&st.external, id)
		}
	}

	for id, wanted in cpu.external_textures {
		view, revision, ok := preview_ui_texture_target(id)
		if !ok || view == {} {
			if ext, had := st.external[id]; had {
				ui_destroy_external_texture(&ext)
				delete_key(&st.external, id)
			}
			continue
		}
		if existing, found := st.external[id]; found {
			if existing.view == view && existing.revision == revision {
				existing.width = wanted.width
				existing.height = wanted.height
				st.external[id] = existing
				continue
			}
			// The producer recreated its target: the descriptor set now points at
			// a destroyed view, so wait for the old submissions before replacing.
			vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)
			ui_destroy_external_texture(&existing)
			delete_key(&st.external, id)
		}
		sets: [1]vk.DescriptorSet
		if !ui_allocate_descriptor_sets(st.texture_layout, sets[:]) {
			log.warn("[BF_GPU/Vulkan] UI external texture: descriptor set allocation failed")
			continue
		}
		set := sets[0]
		image_info := vk.DescriptorImageInfo {
			sampler     = st.sampler,
			imageView   = view,
			imageLayout = .SHADER_READ_ONLY_OPTIMAL,
		}
		write := vk.WriteDescriptorSet {
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = set,
			dstBinding      = 0,
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			descriptorCount = 1,
			pImageInfo      = &image_info,
		}
		vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, 1, &write, 0, nil)
		st.external[id] = UI_External_Texture {
			set      = set,
			view     = view,
			width    = wanted.width,
			height   = wanted.height,
			revision = revision,
		}
	}
}

// vulkan_ui_prepare_frame reconciles the GPU texture table with the CPU one.
// Runs on the render thread before the frame command buffer is recorded.
vulkan_ui_prepare_frame :: proc() {
	st := &UI_RENDER
	if !st.initialized || GPU_UI_BLOCK == nil do return
	st.ui_consumed = false
	// Only pay for the capture target when a glass shape can sample it; a
	// resize drops it so the next glass frame rebuilds it at the new size.
	if gpu_ui_frame_has_glass() {
		if !ui_backdrop_ensure(st) {
			@(static) logged: bool
			if !logged {
				logged = true
				log.warn("[BF_GPU/Vulkan] UI backdrop: capture unavailable; glass falls back to opaque")
			}
		}
	}
	// The retained layer follows the swapchain extent; a resize recreates it.
	if st.layer_enabled && !ui_layer_ensure(st) {
		st.layer_enabled = false
		log.warn("[BF_GPU/Vulkan] UI layer: unavailable; drawing directly")
	}
	cpu := &GPU_UI_BLOCK.state

	// Drop GPU textures whose CPU source disappeared.
	removed: [dynamic]u32
	defer delete(removed)
	for id in st.textures {
		if _, ok := cpu.textures[id]; !ok do append(&removed, id)
	}
	for id in removed {
		if gpu, ok := st.textures[id]; ok {
			ui_destroy_gpu_texture(&gpu)
			delete_key(&st.textures, id)
		}
	}

	ui_prepare_external_textures(st, cpu)

	if len(cpu.pending) == 0 {
		cpu.textures_dirty = false
		return
	}

	if vulkan_ui_prepare_async(cpu) {
		cpu.textures_dirty = false
		return
	}
	if vulkan_ui_prepare_blocking(cpu) {
		cpu.textures_dirty = false
	}
}

// Frame buffers + recording

vulkan_ui_upload_frame :: proc() {
	st := &UI_RENDER
	if !st.initialized || GPU_UI_BLOCK == nil do return
	cpu := &GPU_UI_BLOCK.state
	slot := int(BF_GPU_STATE.vulkan.frame_index)

	vb := &st.vertex_buffers[slot]
	ib := &st.index_buffers[slot]

	if len(cpu.vertices) > 0 {
		bytes := len(cpu.vertices) * int(UI_VERTEX_STRIDE)
		if !ui_ensure_buffer(vb, bytes, {.VERTEX_BUFFER}) do return
		if vb.revision != cpu.frame_revision {
			mem.copy(vb.mapped, raw_data(cpu.vertices), bytes)
			_ = vma.FlushAllocation(BF_GPU_STATE.vulkan.allocator, vb.buffer.allocation, 0, vk.DeviceSize(bytes))
			vb.revision = cpu.frame_revision
		}
	}

	if len(cpu.indices) > 0 {
		bytes := len(cpu.indices) * size_of(u32)
		if !ui_ensure_buffer(ib, bytes, {.INDEX_BUFFER}) do return
		if ib.revision != cpu.frame_revision {
			mem.copy(ib.mapped, raw_data(cpu.indices), bytes)
			_ = vma.FlushAllocation(BF_GPU_STATE.vulkan.allocator, ib.buffer.allocation, 0, vk.DeviceSize(bytes))
			ib.revision = cpu.frame_revision
		}
	}
}

// ui_record_backdrop_capture blits the current swapchain contents into the
// glass backdrop image and rebuilds its mip chain. The swapchain comes in as a
// colour attachment and is left that way.
@(private)
ui_record_backdrop_capture :: proc(cmd: vk.CommandBuffer, image_index: u32) {
	bd := &UI_RENDER.backdrop
	if bd.image.image == {} || bd.mips == 0 do return
	swap := &BF_GPU_STATE.vulkan.swapchain
	if int(image_index) >= len(swap.images) do return

	src := swap.images[image_index]
	level_one := vk.ImageSubresourceRange{aspectMask = {.COLOR}, levelCount = 1, layerCount = 1}

	// swapchain: COLOR_ATTACHMENT -> TRANSFER_SRC
	frame_recorder_image_barrier(
		cmd, src, level_one,
		.COLOR_ATTACHMENT_OPTIMAL, .TRANSFER_SRC_OPTIMAL,
		{.COLOR_ATTACHMENT_OUTPUT}, {.COLOR_ATTACHMENT_WRITE},
		{.TRANSFER}, {.TRANSFER_READ},
	)
	swap.image_layouts[image_index] = .TRANSFER_SRC_OPTIMAL

	// backdrop: previous layout (or UNDEFINED) -> TRANSFER_DST for every level
	src_stage: vk.PipelineStageFlags2 = {.TOP_OF_PIPE}
	src_access: vk.AccessFlags2 = {}
	old_layout := vk.ImageLayout.UNDEFINED
	if bd.initialized {
		src_stage = {.FRAGMENT_SHADER}
		src_access = {.SHADER_READ}
		old_layout = .SHADER_READ_ONLY_OPTIMAL
	}
	frame_recorder_image_barrier(
		cmd, bd.image.image,
		{aspectMask = {.COLOR}, levelCount = bd.mips, layerCount = 1},
		old_layout, .TRANSFER_DST_OPTIMAL,
		src_stage, src_access,
		{.TRANSFER}, {.TRANSFER_WRITE},
	)

	blit_level := proc(
		cmd: vk.CommandBuffer,
		src_image, dst_image: vk.Image,
		src_level, dst_level, src_w, src_h, dst_w, dst_h: u32,
	) {
		blit := vk.ImageBlit {
			srcSubresource = {aspectMask = {.COLOR}, mipLevel = src_level, layerCount = 1},
			dstSubresource = {aspectMask = {.COLOR}, mipLevel = dst_level, layerCount = 1},
		}
		blit.srcOffsets[1] = {i32(src_w), i32(src_h), 1}
		blit.dstOffsets[1] = {i32(dst_w), i32(dst_h), 1}
		vk.CmdBlitImage(cmd, src_image, .TRANSFER_SRC_OPTIMAL, dst_image, .TRANSFER_DST_OPTIMAL, 1, &blit, .LINEAR)
	}

	// Level 0: half-resolution copy of the whole window.
	blit_level(
		cmd, src, bd.image.image, 0, 0,
		swap.extent.width, swap.extent.height, bd.width, bd.height,
	)

	// Every further level halves the one above it.
	for level in u32(1) ..< bd.mips {
		prev := level - 1
		frame_recorder_image_barrier(
			cmd, bd.image.image,
			{aspectMask = {.COLOR}, baseMipLevel = prev, levelCount = 1, layerCount = 1},
			.TRANSFER_DST_OPTIMAL, .TRANSFER_SRC_OPTIMAL,
			{.TRANSFER}, {.TRANSFER_WRITE},
			{.TRANSFER}, {.TRANSFER_READ},
		)
		blit_level(
			cmd, bd.image.image, bd.image.image, prev, level,
			max(bd.width >> prev, 1), max(bd.height >> prev, 1),
			max(bd.width >> level, 1), max(bd.height >> level, 1),
		)
	}

	// backdrop: the sampled levels are the ones the blit chain read from
	// (TRANSFER_SRC); the last one only ever received (TRANSFER_DST).
	if bd.mips > 1 {
		frame_recorder_image_barrier(
			cmd, bd.image.image,
			{aspectMask = {.COLOR}, levelCount = bd.mips - 1, layerCount = 1},
			.TRANSFER_SRC_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL,
			{.TRANSFER}, {.TRANSFER_READ},
			{.FRAGMENT_SHADER}, {.SHADER_READ},
		)
	}
	frame_recorder_image_barrier(
		cmd, bd.image.image,
		{aspectMask = {.COLOR}, baseMipLevel = bd.mips - 1, levelCount = 1, layerCount = 1},
		.TRANSFER_DST_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL,
		{.TRANSFER}, {.TRANSFER_WRITE},
		{.FRAGMENT_SHADER}, {.SHADER_READ},
	)
	bd.initialized = true

	// swapchain: TRANSFER_SRC -> COLOR_ATTACHMENT
	frame_recorder_image_barrier(
		cmd, src, level_one,
		.TRANSFER_SRC_OPTIMAL, .COLOR_ATTACHMENT_OPTIMAL,
		{.TRANSFER}, {.TRANSFER_READ},
		{.COLOR_ATTACHMENT_OUTPUT}, {.COLOR_ATTACHMENT_READ, .COLOR_ATTACHMENT_WRITE},
	)
	swap.image_layouts[image_index] = .COLOR_ATTACHMENT_OPTIMAL
}

// vulkan_ui_record draws the retained UI frame into the swapchain image for
// the standalone overlay pass. It owns both swapchain transitions.
vulkan_ui_record :: proc(cmd: vk.CommandBuffer, image_index: u32) -> bool {
	st := &UI_RENDER
	if st.ui_consumed {
		// The composite pass already drew this frame's UI; do not draw it twice.
		return true
	}

	if BF_GPU_STATE.vulkan.swapchain.image_layouts[image_index] != .COLOR_ATTACHMENT_OPTIMAL {
		vulkan_transition_swapchain_to_color_attachment(cmd, image_index)
	}
	if !vulkan_ui_draw(cmd, image_index) do return false

	if BF_GPU_STATE.vulkan.swapchain.image_layouts[image_index] != .PRESENT_SRC_KHR {
		vulkan_transition_swapchain_to_present(cmd, image_index)
	}
	return true
}

// vulkan_ui_draw records the retained UI frame into an image that already
// holds the composited scene and is in COLOR_ATTACHMENT_OPTIMAL. It performs no
// layout transitions: vulkan_ui_record wraps it with the standalone overlay's
// transitions, and the post chain calls it directly when the composite wrote
// the swapchain.
vulkan_ui_draw :: proc(cmd: vk.CommandBuffer, image_index: u32) -> bool {
	st := &UI_RENDER
	if !st.initialized || st.pipeline == nil || GPU_UI_BLOCK == nil do return true
	cpu := &GPU_UI_BLOCK.state
	if !cpu.frame_valid || len(cpu.commands) == 0 || len(cpu.vertices) == 0 || len(cpu.indices) == 0 do return true

	vulkan_ui_upload_frame()

	@(static) logged_frame: bool
	if !logged_frame {
		logged_frame = true
		log.infof(
			"[BF_GPU/Vulkan] UI frame: vertices=%d indices=%d commands=%d",
			len(cpu.vertices),
			len(cpu.indices),
			len(cpu.commands),
		)
	}

	slot := int(BF_GPU_STATE.vulkan.frame_index)
	vb := &st.vertex_buffers[slot]
	ib := &st.index_buffers[slot]
	if vb.buffer.buffer == {} || ib.buffer.buffer == {} do return true

	// Glass shapes sample the live scene, so a glass frame captures the
	// backdrop first and repaints just the glass rectangles in the layer.
	glass_live := cpu.frame_has_glass && st.backdrop.image.image != {} && st.backdrop.mips > 0
	if st.layer_enabled && st.layer.image.image != {} {
		if glass_live {
			ui_record_backdrop_capture(cmd, image_index)
		}
		if ui_layer_paint(cmd, st, cpu, glass_live) {
			ui_layer_composite(cmd, image_index, st)
		}
		return true
	}

	// Glass reads the scene the composite already wrote, so the capture has to
	// run before the UI blends on top of it.
	if st.layer.image.image != {} {
		st.layer.needs_full = true
	}
	if cpu.frame_has_glass && st.backdrop.image.image != {} {
		ui_record_backdrop_capture(cmd, image_index)
	}

	extent := BF_GPU_STATE.vulkan.swapchain.extent
	attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = BF_GPU_STATE.vulkan.swapchain.image_views[image_index],
		imageLayout = .COLOR_ATTACHMENT_OPTIMAL,
		loadOp      = .LOAD,
		storeOp     = .STORE,
	}
	info := vk.RenderingInfo {
		sType                = .RENDERING_INFO,
		renderArea           = vk.Rect2D{offset = {0, 0}, extent = extent},
		layerCount           = 1,
		colorAttachmentCount = 1,
		pColorAttachments    = &attachment,
	}
	vk.CmdBeginRendering(cmd, &info)

	pipeline, layout := vulkan_pipeline_vk(st.pipeline)
	if pipeline == {} || layout == {} {
		vk.CmdEndRendering(cmd)
		return false
	}
	vulkan_cmd_bind_graphics(cmd, pipeline)

	viewport := vk.Viewport {
		x = 0, y = 0,
		width = f32(extent.width), height = f32(extent.height),
		minDepth = 0, maxDepth = 1,
	}
	// The direct path draws into the swapchain the scene was re-rendered into
	// this frame, so every pixel of the frame has to be replayed. `frame_partial`
	// only applies to the retained layer, which keeps the rest of its pixels.
	scissor := vk.Rect2D{offset = {0, 0}, extent = extent}
	vk.CmdSetViewport(cmd, 0, 1, &viewport)
	vk.CmdSetScissor(cmd, 0, 1, &scissor)

	pc := UI_Push_Constant {
		viewport      = {f32(extent.width), f32(extent.height)},
		backdrop_mips = f32(st.backdrop.mips),
	}
	vk.CmdPushConstants(cmd, layout, {.VERTEX, .FRAGMENT}, 0, u32(size_of(pc)), &pc)

	buffers := [1]vk.Buffer {vb.buffer.buffer}
	offsets := [1]vk.DeviceSize {0}
	vk.CmdBindVertexBuffers(cmd, 0, 1, &buffers[0], &offsets[0])
	vk.CmdBindIndexBuffer(cmd, ib.buffer.buffer, 0, .UINT32)

	for command in cpu.commands {
		if command.index_count == 0 do continue
		tex_set, found := ui_texture_set(st, command.texture)
		if !found do continue
		sets := [2]vk.DescriptorSet {tex_set, st.backdrop_sets[slot]}
		vulkan_descriptor_bind_classic_sets(cmd, .GRAPHICS, layout, 0, 2, &sets[0])
		vk.CmdDrawIndexed(cmd, command.index_count, 1, command.index_offset, 0, 0)
	}

	vk.CmdEndRendering(cmd)

	return true
}
