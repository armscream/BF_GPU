// BF_GPU/UI_Draw.odin
//
// Receiver side of the "BF_GPU.UI" service: BF_UI (CalcUI) submits one
// UI_Draw_Frame at .PreRender and this module copies it (plus atlas textures) so
// the submission outlives BF_UI's per-frame scratch storage. module_register in
// Mod.odin registers the service and calls gpu_ui_service_destroy on unload.
package BF_GPU

import "core:log"
import "core:mem"
import "../../Core"

import CoreUI "../../Core/UI"
GPU_UI_Texture :: struct {
	width:    i32,
	height:   i32,
	revision: u64,
}

// A texture upload waits here between the BF_UI call and the render thread's
// prepare step. Pixels are owned copies, so BF_UI's draw-list scratch can be
// reused immediately.
GPU_UI_Pending_Upload :: struct {
	id:     u32,
	pixels: []u8,
	width:  i32,
	height: i32,
	x:      i32,
	y:      i32,
	full:   bool,
}

GPU_UI_External_Texture :: struct {
	width:    i32,
	height:   i32,
}

GPU_UI_State :: struct {
	allocator:   mem.Allocator,
	vertices:    [dynamic]CoreUI.UI_Draw_Vertex,
	indices:     [dynamic]u32,
	commands:    [dynamic]CoreUI.UI_Draw_Command,
	textures:    map[u32]GPU_UI_Texture,
	// external_textures are renderer-owned GPU images bound as UI texture ids
	// (preview viewports). They never pass through the CPU upload queue.
	external_textures: map[u32]GPU_UI_External_Texture,
	pending:     [dynamic]GPU_UI_Pending_Upload,
	// Torn-out panels: one per popup window, with its own draw list and
	// swapchain. See UI_Targets.odin.
	targets:     [dynamic]GPU_UI_Target,
	frame_width:   i32,
	frame_height:  i32,
	frame_scale:   f32,
	frame_revision: u64,
	frame_valid:   bool,
	// A partial frame only repaints `frame_dirty` in the retained UI layer;
	// the direct overlay path ignores it because the scene overwrote the
	// swapchain this frame.
	frame_partial: bool,
	frame_dirty:   [4]f32,
	// True when any submitted command draws a backdrop-glass shape; only then does
	// the render thread capture + blur the scene.
	frame_has_glass: bool,

	textures_dirty:       bool,
	texture_revision:     u64,

	submit_count:       u64,
	submitted_vertices: u64,
	submitted_indices:  u64,
	submitted_commands: u64,
}

GPU_UI_Service_Block :: struct {
	vtable: CoreUI.UI_Draw_Service_ABI,
	state:  GPU_UI_State,
}

@(private)
GPU_UI_BLOCK: ^GPU_UI_Service_Block

// gpu_ui_service_new allocates the service block and fills the vtable.
// The caller registers &block.vtable with the component registration API.
gpu_ui_service_new :: proc(allocator: mem.Allocator = context.allocator) -> ^GPU_UI_Service_Block {
	block := new(GPU_UI_Service_Block, allocator)
	if block == nil {
		log.error("[BF_GPU] UI service: out of memory")
		return nil
	}
	block.state = GPU_UI_State{
		allocator         = allocator,
		textures          = make(map[u32]GPU_UI_Texture, allocator),
		external_textures = make(map[u32]GPU_UI_External_Texture, allocator),
		pending           = make([dynamic]GPU_UI_Pending_Upload, 0, 16, allocator),
		targets           = make([dynamic]GPU_UI_Target, 0, 4, allocator),
	}
	block.vtable = CoreUI.UI_Draw_Service_ABI{
		instance                = cast(rawptr)&block.vtable,
		destroy                 = gpu_ui_service_destroy,
		texture_create          = gpu_ui_texture_create,
		texture_update          = gpu_ui_texture_update,
		texture_destroy         = gpu_ui_texture_destroy,
		submit                  = gpu_ui_submit,
		target_submit           = gpu_ui_target_submit,
		target_release          = gpu_ui_target_release,
		api_version             = CoreUI.UI_DRAW_SERVICE_VERSION,
		texture_bind_external   = gpu_ui_texture_bind_external,
		texture_unbind_external = gpu_ui_texture_unbind_external,
	}
	return block
}

gpu_ui_service_destroy :: proc(instance: rawptr) {
	if instance == nil do return
	// The vtable is the first field of the block, so the registered
	// address is also the block address.
	block := cast(^GPU_UI_Service_Block)instance
	state := &block.state

	for &upload in state.pending {
		delete(upload.pixels, state.allocator)
	}
	delete(state.pending)
	delete(state.textures)
	delete(state.external_textures)

	for i := len(state.targets) - 1; i >= 0; i -= 1 {
		ui_target_gpu_destroy(&state.targets[i])
		delete(state.targets[i].vertices)
		delete(state.targets[i].indices)
		delete(state.targets[i].commands)
	}
	delete(state.targets)

	delete(state.vertices)
	delete(state.indices)
	delete(state.commands)

	allocator := state.allocator
	block^ = {}
	free(block, allocator)
}

// ui_drop_pending removes every queued upload for a texture id and frees
// their pixels.
@(private)
ui_drop_pending :: proc(state: ^GPU_UI_State, id: u32) {
	i := 0
	for i < len(state.pending) {
		if state.pending[i].id == id {
			delete(state.pending[i].pixels, state.allocator)
			ordered_remove(&state.pending, i)
		} else {
			i += 1
		}
	}
}

gpu_ui_texture_create :: proc(instance: rawptr, id: u32, pixels: [^]u8, width, height: i32) -> bool {
	block := cast(^GPU_UI_Service_Block)instance
	if block == nil || width <= 0 || height <= 0 || pixels == nil do return false
	state := &block.state

	bytes := int(width) * int(height) * 4
	data := make([]u8, bytes, state.allocator)
	if data == nil do return false
	copy(data, pixels[:bytes])

	ui_drop_pending(state, id)
	append(&state.pending, GPU_UI_Pending_Upload {
		id     = id,
		pixels = data,
		width  = width,
		height = height,
		full   = true,
	})

	state.textures[id] = GPU_UI_Texture {
		width    = width,
		height   = height,
		revision = state.texture_revision,
	}
	state.texture_revision += 1
	state.textures_dirty = true
	return true
}

gpu_ui_texture_update :: proc(
	instance: rawptr,
	id: u32,
	regions: [^]CoreUI.UI_Texture_Region,
	count: u32,
) -> bool {
	block := cast(^GPU_UI_Service_Block)instance
	if block == nil || regions == nil || count == 0 do return false
	state := &block.state

	tex, ok := state.textures[id]
	if !ok do return false

	staged := 0
	for region in regions[:count] {
		if region.pixels == nil || region.width <= 0 || region.height <= 0 do continue
		if region.x < 0 || region.y < 0 do continue
		if region.x + region.width > tex.width || region.y + region.height > tex.height do continue

		row_bytes := int(region.width) * 4
		bytes := row_bytes * int(region.height)
		data := make([]u8, bytes, state.allocator)
		if data == nil do continue
		for row in 0 ..< int(region.height) {
			src := region.pixels[row * row_bytes:][:row_bytes]
			dst := data[row * row_bytes:][:row_bytes]
			copy(dst, src)
		}
		append(&state.pending, GPU_UI_Pending_Upload {
			id     = id,
			pixels = data,
			width  = region.width,
			height = region.height,
			x      = region.x,
			y      = region.y,
		})
		staged += 1
	}

	if staged == 0 do return false
	tex.revision = state.texture_revision
	state.texture_revision += 1
	state.textures[id] = tex
	state.textures_dirty = true
	return true
}

gpu_ui_texture_destroy :: proc(instance: rawptr, id: u32) {
	block := cast(^GPU_UI_Service_Block)instance
	if block == nil do return
	state := &block.state
	ui_drop_pending(state, id)
	if _, ok := state.textures[id]; ok {
		delete_key(&state.textures, id)
		state.textures_dirty = true
	}
	if _, ok := state.external_textures[id]; ok {
		delete_key(&state.external_textures, id)
	}
}

// gpu_ui_texture_bind_external registers a renderer-owned GPU image as a UI
// texture handle. The renderer supplies the dimensions and owns the image,
// view, sampler and descriptor set; this only records the mapping so the draw
// pass can resolve the texture id without a CPU upload.
gpu_ui_texture_bind_external :: proc(
	instance: rawptr,
	id: u32,
	width, height: i32,
) -> bool {
	block := cast(^GPU_UI_Service_Block)instance
	if block == nil || id == CoreUI.UI_ICON_NONE || width <= 0 || height <= 0 {
		return false
	}
	state := &block.state
	if state.external_textures == nil {
		state.external_textures = make(map[u32]GPU_UI_External_Texture, state.allocator)
	}
	state.external_textures[id] = GPU_UI_External_Texture{width = width, height = height}
	return true
}

gpu_ui_texture_unbind_external :: proc(instance: rawptr, id: u32) {
	block := cast(^GPU_UI_Service_Block)instance
	if block == nil || id == CoreUI.UI_ICON_NONE do return
	if _, ok := block.state.external_textures[id]; ok {
		delete_key(&block.state.external_textures, id)
	}
}

// Internal helpers so BF_GPU providers can bind their own targets without
// resolving the service registry again.
gpu_ui_external_bind :: proc(id: u32, width, height: i32) -> bool {
	if GPU_UI_BLOCK == nil do return false
	return gpu_ui_texture_bind_external(cast(rawptr)&GPU_UI_BLOCK.vtable, id, width, height)
}

gpu_ui_external_unbind :: proc(id: u32) {
	if GPU_UI_BLOCK == nil do return
	gpu_ui_texture_unbind_external(cast(rawptr)&GPU_UI_BLOCK.vtable, id)
}

@(private)
ui_copy_frame :: proc(
	vertices: ^[dynamic]CoreUI.UI_Draw_Vertex,
	indices: ^[dynamic]u32,
	commands: ^[dynamic]CoreUI.UI_Draw_Command,
	frame: ^CoreUI.UI_Draw_Frame,
) {
	resize(vertices, int(frame.vertex_count))
	if frame.vertex_count > 0 && frame.vertices != nil {
		copy(vertices[:], frame.vertices[:frame.vertex_count])
	}
	resize(indices, int(frame.index_count))
	if frame.index_count > 0 && frame.indices != nil {
		copy(indices[:], frame.indices[:frame.index_count])
	}
	resize(commands, int(frame.command_count))
	if frame.command_count > 0 && frame.commands != nil {
		copy(commands[:], frame.commands[:frame.command_count])
	}
}

gpu_ui_submit :: proc(instance: rawptr, frame: ^CoreUI.UI_Draw_Frame) -> bool {
	block := cast(^GPU_UI_Service_Block)instance
	if block == nil || frame == nil do return false
	state := &block.state

	// The draw list is retained: if CalcUI did not rebuild it and the viewport
	// did not change, the previous copy is still current.
	if state.frame_valid &&
	   state.frame_revision == frame.revision &&
	   state.frame_width == frame.viewport_width &&
	   state.frame_height == frame.viewport_height &&
	   state.frame_scale == frame.scale &&
	   int(frame.vertex_count) == len(state.vertices) &&
	   int(frame.index_count) == len(state.indices) &&
	   int(frame.command_count) == len(state.commands) {
		state.submit_count += 1
		return true
	}

	ui_copy_frame(&state.vertices, &state.indices, &state.commands, frame)

	state.frame_width    = frame.viewport_width
	state.frame_height   = frame.viewport_height
	state.frame_scale    = frame.scale
	state.frame_revision = frame.revision
	state.frame_partial  = frame.partial
	state.frame_dirty    = frame.dirty_rect
	state.frame_valid    = true

	has_glass := false
	for command in state.commands {
		if command.glass {
			has_glass = true
			break
		}
	}
	state.frame_has_glass = has_glass

	state.submit_count       += 1
	state.submitted_vertices += u64(frame.vertex_count)
	state.submitted_indices  += u64(frame.index_count)
	state.submitted_commands += u64(frame.command_count)
	return true
}

// gpu_ui_frame_valid reports whether a UI frame has been submitted since the
// module started.
gpu_ui_frame_valid :: proc() -> bool {
	return GPU_UI_BLOCK != nil && GPU_UI_BLOCK.state.frame_valid
}

// gpu_ui_target_submit copies one popup window's draw list. No Vulkan work, so it
// is safe on the .PreRender worker; the surface/swapchain is created lazily by
// gpu_ui_present_targets on the render pass.
gpu_ui_target_submit :: proc(instance: rawptr, window: rawptr, frame: ^CoreUI.UI_Draw_Frame) -> bool {
	block := cast(^GPU_UI_Service_Block)instance
	if block == nil || window == nil || frame == nil do return false
	state := &block.state

	t := ui_target_find(state, window)
	if t == nil {
		append(&state.targets, GPU_UI_Target {
			window   = window,
			vertices = make([dynamic]CoreUI.UI_Draw_Vertex, 0, int(frame.vertex_count) + 64, state.allocator),
			indices  = make([dynamic]u32, 0, int(frame.index_count) + 128, state.allocator),
			commands = make([dynamic]CoreUI.UI_Draw_Command, 0, int(frame.command_count) + 16, state.allocator),
			dirty    = true,
		})
		t = &state.targets[len(state.targets) - 1]
	}

	if t.valid &&
	   t.revision == frame.revision &&
	   t.width == frame.viewport_width &&
	   t.height == frame.viewport_height &&
	   int(frame.vertex_count) == len(t.vertices) &&
	   int(frame.index_count) == len(t.indices) &&
	   int(frame.command_count) == len(t.commands) {
		return true
	}

	ui_copy_frame(&t.vertices, &t.indices, &t.commands, frame)

	t.revision = frame.revision
	t.width    = frame.viewport_width
	t.height   = frame.viewport_height
	t.valid    = true
	t.dirty    = true
	return true
}

// gpu_ui_target_release destroys the Vulkan surface/swapchain for a popup
// window. BF_UI calls it before destroying the window itself.
gpu_ui_target_release :: proc(instance: rawptr, window: rawptr) {
	block := cast(^GPU_UI_Service_Block)instance
	if block == nil || window == nil do return
	ui_target_forget(&block.state, window)
}

@(private)
ui_target_find :: proc(state: ^GPU_UI_State, window: rawptr) -> ^GPU_UI_Target {
	for &t in state.targets {
		if t.window == window do return &t
	}
	return nil
}

// ui_target_forget destroys one target and removes it from the list.
@(private)
ui_target_forget :: proc(state: ^GPU_UI_State, window: rawptr) {
	for i := 0; i < len(state.targets); i += 1 {
		if state.targets[i].window != window do continue
		ui_target_gpu_destroy(&state.targets[i])
		delete(state.targets[i].vertices)
		delete(state.targets[i].indices)
		delete(state.targets[i].commands)
		ordered_remove(&state.targets, i)
		return
	}
}

// gpu_ui_target_destroy_window is the Window.odin teardown hook. It uses the
// service block rather than the registered vtable so it also works while the
// registry is unwinding.
gpu_ui_target_destroy_window :: proc(window: rawptr) {
	if GPU_UI_BLOCK == nil do return
	ui_target_forget(&GPU_UI_BLOCK.state, window)
}

// gpu_ui_frame_drawable reports whether the submitted frame has anything to
// draw, letting the render thread skip an empty overlay pass.
gpu_ui_frame_drawable :: proc() -> bool {
	if GPU_UI_BLOCK == nil do return false
	state := &GPU_UI_BLOCK.state
	return state.frame_valid &&
	       len(state.commands) > 0 &&
	       len(state.vertices) > 0 &&
	       len(state.indices) > 0
}

// gpu_ui_frame_has_glass reports whether the frame draws backdrop glass; the
// render thread only captures and blurs the scene when it does.
gpu_ui_frame_has_glass :: proc() -> bool {
	return gpu_ui_frame_drawable() && GPU_UI_BLOCK.state.frame_has_glass
}
