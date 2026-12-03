// BF_GPU/Debug_View.odin
//
// Debug visualization selection and recording. The selected view is exposed
// through the Renderer_Service_ABI; the geometry debug channel is pushed into
// Traditional.frag, the fullscreen views composite in Post_Chain, and this
// file owns the chunk-bounds line pass. Everything here is DEBUG-only.

package BF_GPU

import "core:log"
import "core:os"
import "core:strconv"
import "core:strings"
import "core:sync"
import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"
import mth "../../Core/BF_Math"
import "../../Core"

Debug_View :: Core.Debug_View
Renderer_Debug_Settings :: Core.Renderer_Debug_Settings

DEBUG_VIEW_ENV :: "BF_GPU_DEBUG_VIEW"

@(private)
DEBUG_VIEW_NAMES := [Debug_View]string {
	.Off              = "Off",
	.Wireframe        = "Wireframe",
	.Normals          = "Normals",
	.Albedo           = "Albedo",
	.Metallic         = "Metallic",
	.Roughness        = "Roughness",
	.AmbientOcclusion = "AmbientOcclusion",
	.Depth            = "Depth",
	.HiZ              = "HiZ",
	.Overdraw         = "Overdraw",
	.LightComplexity  = "LightComplexity",
	.ChunkBounds      = "ChunkBounds",
	.LOD              = "LOD",
	.ShadowMap        = "ShadowMap",
	.Meshlet          = "Meshlet",
	.Bloom            = "Bloom",
	.Custom           = "Custom",
}

debug_view_name :: proc(view: Debug_View) -> string {
	if int(view) < 0 || int(view) >= len(DEBUG_VIEW_NAMES) do return DEBUG_VIEW_NAMES[.Off]
	return DEBUG_VIEW_NAMES[view]
}

// debug_view_from_string accepts an enum name or an ordinal. Names match
// case-insensitively and ignore '_', '-' and whitespace.
debug_view_from_string :: proc(value: string) -> (Debug_View, bool) {
	trimmed := strings.trim_space(value)
	if len(trimmed) == 0 do return .Off, false

	if index, ok := strconv.parse_int(trimmed); ok {
		if index >= 0 && index < len(DEBUG_VIEW_NAMES) {
			return Debug_View(index), true
		}
		return .Off, false
	}

	wanted := normalize_debug_view_name(trimmed)
	for name, view in DEBUG_VIEW_NAMES {
		if normalize_debug_view_name(name) == wanted {
			return view, true
		}
	}
	return .Off, false
}

@(private)
normalize_debug_view_name :: proc(name: string) -> string {
	b := strings.builder_make(context.temp_allocator)
	for r in name {
		ch := r
		switch ch {
		case '_', '-', ' ', '\t':
			continue
		}
		if ch >= 'A' && ch <= 'Z' do ch += 'a' - 'A'
		strings.write_rune(&b, ch)
	}
	return strings.to_string(b)
}

// renderer_debug_settings_from_env seeds the selection from
// BF_GPU_DEBUG_VIEW in debug builds.
renderer_debug_settings_from_env :: proc() -> Renderer_Debug_Settings {
	settings := Renderer_Debug_Settings{view = .Off}
	when ODIN_DEBUG {
		value := os.get_env_alloc(DEBUG_VIEW_ENV, context.temp_allocator)
		if len(value) == 0 do return settings

		view, ok := debug_view_from_string(value)
		if !ok {
			log.warnf(
				"[BF_GPU] ignoring %s=%q (expected a Debug_View name or index)",
				DEBUG_VIEW_ENV,
				value,
			)
			return settings
		}
		settings.view = view
		log.infof("[BF_GPU] debug view = %s (%s)", debug_view_name(view), DEBUG_VIEW_ENV)
	}
	return settings
}

renderer_debug_settings :: proc(out: ^Renderer_Debug_Settings) {
	if out != nil do out^ = MODULE_STATE_VALUE.debug
}

renderer_set_debug_view :: proc(view: Debug_View) {
	when ODIN_DEBUG {
		MODULE_STATE_VALUE.debug.view = view
	}
}

renderer_set_debug_settings :: proc(settings: ^Renderer_Debug_Settings) {
	if settings == nil do return
	when ODIN_DEBUG {
		MODULE_STATE_VALUE.debug = settings^
	}
}

renderer_get_debug_view :: proc() -> Debug_View {
	return MODULE_STATE_VALUE.debug.view
}

// View classification (used by the geometry and post passes).

// debug_view_geometry_code is the value pushed to Traditional.frag: the
// Debug_View ordinal for the fragment-shading views and 0 otherwise.
debug_view_geometry_code :: proc() -> u32 {
	when ODIN_DEBUG {
		#partial switch MODULE_STATE_VALUE.debug.view {
		case .Wireframe:
			// Degrade to normal shading when the driver lacks fillModeNonSolid.
			return debug_wireframe_pipeline_available() ? u32(MODULE_STATE_VALUE.debug.view) : 0
		case .Normals, .Albedo, .Metallic, .Roughness, .LOD:
			return u32(MODULE_STATE_VALUE.debug.view)
		case:
			return 0
		}
	}
	return 0
}

// debug_view_raw_geometry reports views that replace the shaded HDR image, so
// the sky is skipped and the composite passes the HDR through.
debug_view_raw_geometry :: proc() -> bool {
	when ODIN_DEBUG {
		#partial switch MODULE_STATE_VALUE.debug.view {
		case .Wireframe:
			return debug_wireframe_pipeline_available()
		case .Normals, .Albedo, .Metallic, .Roughness, .LOD:
			return true
		case:
			return false
		}
	}
	return false
}

debug_wireframe_pipeline_available :: proc() -> bool {
	when ODIN_DEBUG {
		return VULKAN_TRADITIONAL_STATE.pipeline_wireframe_opaque != nil &&
			VULKAN_TRADITIONAL_STATE.pipeline_wireframe_transparent != nil
	}
	return false
}

// debug_view_ordinal is the Core.Debug_View ordinal the composite branches on
// (0 = Off, RELEASE always 0).
debug_view_ordinal :: proc() -> u32 {
	when ODIN_DEBUG {
		if MODULE_STATE_VALUE.debug.view == .Wireframe && !debug_wireframe_pipeline_available() {
			return 0
		}
		if MODULE_STATE_VALUE.debug.view == .Overdraw && !debug_overdraw_available() {
			return 0
		}
		return u32(MODULE_STATE_VALUE.debug.view)
	}
	return 0
}

debug_overdraw_available :: proc() -> bool {
	when ODIN_DEBUG {
		return POST_CHAIN_STATE.overdraw.image != {} &&
			VULKAN_TRADITIONAL_STATE.pipeline_overdraw != nil
	}
	return false
}

debug_overdraw_active :: proc() -> bool {
	when ODIN_DEBUG {
		return MODULE_STATE_VALUE.debug.view == .Overdraw && debug_overdraw_available()
	}
	return false
}

// Chunk-bounds line pass.

DEBUG_LINE_MAX_VERTICES :: 16384
DEBUG_LINE_VERTEX_BYTES :: vk.DeviceSize(size_of(Debug_Line_Vertex) * DEBUG_LINE_MAX_VERTICES)

Debug_Line_Vertex :: struct {
	position: [4]f32,
	color:    [4]f32,
}

// PC_Debug_Lines mirrors Shaders/Passes/Debug/Line.vert; the vec4 line
// vertices make the std430 array stride 32 bytes on both sides.
PC_Debug_Lines :: struct {
	vertex_buffer_addr: u64,
	pad0:               u64,
	view_proj:          mth.Mat4,
	vertex_count:       u32,
	pad1:               u32,
	pad2:               u64,
}

#assert(size_of(PC_Debug_Lines) == 96)

@(private)
DEBUG_LINE_EDGES := [12][2]u8 {
	{0, 1}, {1, 2}, {2, 3}, {3, 0},
	{4, 5}, {5, 6}, {6, 7}, {7, 4},
	{0, 4}, {1, 5}, {2, 6}, {3, 7},
}

@(private)
Debug_GPU_State :: struct {
	buffers:  [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	mapped:   [MAX_FRAMES_IN_FLIGHT]rawptr,

	pipeline:        rawptr,
	vertex_shader:   rawptr,
	fragment_shader: rawptr,

	initialized: bool,
}

@(private)
DEBUG_STATE: Debug_GPU_State

// Editor overlay lines

OVERLAY_LINE_CAP :: DEBUG_LINE_MAX_VERTICES

@(private)
Overlay_Lines_State :: struct {
	lock:  sync.Mutex,
	verts: [OVERLAY_LINE_CAP]Debug_Line_Vertex,
	count: int,
}

@(private)
OVERLAY_LINES: Overlay_Lines_State

// overlay_lines_set replaces the editor overlay line set. Safe to call from a
// tool system on any worker; the recording thread copies under the lock.
overlay_lines_set :: proc(vertices: [^]Core.Overlay_Line_Vertex, count: u32) -> bool {
	if count > 0 && vertices == nil do return false
	n := min(int(count), OVERLAY_LINE_CAP)
	sync.mutex_lock(&OVERLAY_LINES.lock)
	OVERLAY_LINES.count = n
	for i in 0 ..< n {
		v := vertices[i]
		OVERLAY_LINES.verts[i] = Debug_Line_Vertex {
			position = {v.position[0], v.position[1], v.position[2], 1.0},
			color    = v.color,
		}
	}
	sync.mutex_unlock(&OVERLAY_LINES.lock)
	return true
}

overlay_lines_clear :: proc() {
	sync.mutex_lock(&OVERLAY_LINES.lock)
	OVERLAY_LINES.count = 0
	sync.mutex_unlock(&OVERLAY_LINES.lock)
}

@(private)
overlay_lines_count :: proc() -> int {
	sync.mutex_lock(&OVERLAY_LINES.lock)
	n := OVERLAY_LINES.count
	sync.mutex_unlock(&OVERLAY_LINES.lock)
	return n
}

// vulkan_debug_init builds the chunk-bounds line pipeline and one mapped
// vertex buffer per frame slot. Called after the traditional / post chain so
// the HDR format is known. Failure disables only the chunk-bounds view.
vulkan_debug_init :: proc() -> bool {
	when ODIN_DEBUG {
		st := &DEBUG_STATE
		if st.initialized do return true
		if VULKAN_STATE.device == nil do return false

		vert := vulkan_backend_compile_shader_impl(
			strings.clone_to_cstring("Passes/Debug/Line.vert", context.temp_allocator),
			strings.clone_to_cstring("vertex", context.temp_allocator),
		)
		if vert == nil {
			log.warn("[BF_GPU/Vulkan] debug: Line.vert compile failed; chunk bounds disabled")
			return false
		}
		frag := vulkan_backend_compile_shader_impl(
			strings.clone_to_cstring("Passes/Debug/Line.frag", context.temp_allocator),
			strings.clone_to_cstring("fragment", context.temp_allocator),
		)
		if frag == nil {
			log.warn("[BF_GPU/Vulkan] debug: Line.frag compile failed; chunk bounds disabled")
			vulkan_backend_destroy_shader_impl(vert)
			return false
		}

		formats := [1]vk.Format{POST_CHAIN_STATE.hdr.format}
		desc := Graphics_Pipeline_Description {
			name                   = "BF_GPU.Debug.Lines",
			vertex_shader          = vert,
			fragment_shader        = frag,
			push_constant_size     = u32(size_of(PC_Debug_Lines)),
			descriptor_set_layouts = nil,
			color_formats          = formats[:],
			depth_format           = VULKAN_TRADITIONAL_STATE.depth_format,
			depth_test             = false,
			depth_write            = false,
			cull_mode              = {},
			front_face             = .CLOCKWISE,
			samples                = vulkan_traditional_msaa_samples(),
			blend_enable           = false,
			line_list              = true,
			uses_classic_sets      = true,
		}
		pipeline := vulkan_create_graphics_pipeline(&desc)
		if pipeline == nil {
			log.warn("[BF_GPU/Vulkan] debug: line pipeline build failed; chunk bounds disabled")
			vulkan_backend_destroy_shader_impl(frag)
			vulkan_backend_destroy_shader_impl(vert)
			return false
		}

		// Publish the pipeline / shaders before the buffer loop so the failure
		// path releases them through vulkan_debug_shutdown.
		st.pipeline        = pipeline
		st.vertex_shader   = vert
		st.fragment_shader = frag

		ok := true
		for slot in 0 ..< MAX_FRAMES_IN_FLIGHT {
			buf, created := vulkan_create_buffer(
				DEBUG_LINE_VERTEX_BYTES,
				{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
				.CPU_TO_GPU,
			)
			if !created {
				ok = false
				break
			}
			mapped: rawptr
			if vma.MapMemory(VULKAN_STATE.allocator, buf.allocation, &mapped) != .SUCCESS {
				vulkan_destroy_buffer_now(&buf)
				ok = false
				break
			}
			st.buffers[slot] = buf
			st.mapped[slot] = mapped
		}

		if !ok {
			vulkan_debug_shutdown()
			log.warn("[BF_GPU/Vulkan] debug: line buffers unavailable; chunk bounds disabled")
			return false
		}

		st.initialized = true
		log.info("[BF_GPU/Vulkan] debug visualization ready (chunk-bounds line pass)")
		return true
	}
	return false
}

vulkan_debug_shutdown :: proc() {
	st := &DEBUG_STATE
	for slot in 0 ..< MAX_FRAMES_IN_FLIGHT {
		if st.buffers[slot].allocation != nil {
			if st.mapped[slot] != nil {
				vma.UnmapMemory(VULKAN_STATE.allocator, st.buffers[slot].allocation)
			}
			vulkan_destroy_buffer_now(&st.buffers[slot])
		}
	}
	if st.pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.pipeline)
	}
	if st.fragment_shader != nil {
		vulkan_backend_destroy_shader_impl(st.fragment_shader)
	}
	if st.vertex_shader != nil {
		vulkan_backend_destroy_shader_impl(st.vertex_shader)
	}
	st^ = {}
}

// debug_lines_build fills this slot's mapped buffer with the chunk AABB edges
// (when `include_chunks`) and the editor overlay lines, then returns its device
// address. Runs on the frame-recording thread; the overlay set is copied under
// its lock.
@(private)
debug_lines_build :: proc(slot: int, include_chunks: bool) -> (addr: u64, vertex_count: u32) {
	when ODIN_DEBUG {
		st := &DEBUG_STATE
		if !st.initialized || slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return 0, 0
		if st.mapped[slot] == nil do return 0, 0

		verts := cast([^]Debug_Line_Vertex)st.mapped[slot]
		count := 0
		if include_chunks {
			for chunk, i in MODULE_STATE_VALUE.scene.chunks {
				if count + len(DEBUG_LINE_EDGES) * 2 > DEBUG_LINE_MAX_VERTICES do break

				mn := chunk.bounds.min
				mx := chunk.bounds.max
				corners := [8][3]f32 {
					{mn.x, mn.y, mn.z}, {mx.x, mn.y, mn.z},
					{mx.x, mx.y, mn.z}, {mn.x, mx.y, mn.z},
					{mn.x, mn.y, mx.z}, {mx.x, mn.y, mx.z},
					{mx.x, mx.y, mx.z}, {mn.x, mx.y, mx.z},
				}
				// Populated chunks are green; empty chunks are grey. Values are
				// scene-referred so they survive exposure + tonemapping; the
				// per-chunk brightness break keeps adjacent bounds separable.
				tint: f32 = 0.75 + 0.25 * f32(i % 3)
				color := [4]f32{1.0, 4.0, 1.5, 1.0}
				if chunk.instance_count == 0 {
					color = {2.0, 2.0, 2.0, 1.0}
				}
				color[0] *= tint
				color[1] *= tint
				color[2] *= tint

				for edge in DEBUG_LINE_EDGES {
					for corner_index in edge {
						verts[count] = Debug_Line_Vertex {
							position = {corners[corner_index][0], corners[corner_index][1], corners[corner_index][2], 1.0},
							color    = color,
						}
						count += 1
					}
				}
			}
		}

		sync.mutex_lock(&OVERLAY_LINES.lock)
		for i in 0 ..< OVERLAY_LINES.count {
			if count >= DEBUG_LINE_MAX_VERTICES do break
			verts[count] = OVERLAY_LINES.verts[i]
			count += 1
		}
		sync.mutex_unlock(&OVERLAY_LINES.lock)

		// The mapping is usually coherent (CPU_TO_GPU); the explicit flush keeps
		// non-coherent heaps correct and is ignored when coherent.
		_ = vma.FlushAllocation(VULKAN_STATE.allocator, st.buffers[slot].allocation, 0, vk.DeviceSize(vk.WHOLE_SIZE))
		return u64(st.buffers[slot].device_address), u32(count)
	}
	return 0, 0
}

// debug_record_lines draws the chunk-bounds and editor-overlay lines inside the
// traditional HDR scope.
debug_record_lines :: proc(cmd: vk.CommandBuffer) {
	when ODIN_DEBUG {
		if cmd == {} do return
		include_chunks := MODULE_STATE_VALUE.debug.view == .ChunkBounds
		if !include_chunks && overlay_lines_count() == 0 do return
		st := &DEBUG_STATE
		if !st.initialized || st.pipeline == nil do return

		gpu := &MODULE_STATE_VALUE.gpu
		camera_index := int(gpu.frame_active_camera)
		if camera_index < 0 || camera_index >= len(gpu.cameras.data) do return
		view_proj := gpu.cameras.data[camera_index].view_proj_vulkan

		slot := int(VULKAN_STATE.frame_index)
		addr, count := debug_lines_build(slot, include_chunks)
		if addr == 0 || count == 0 do return

		pipeline, layout := vulkan_pipeline_vk(st.pipeline)
		if pipeline == {} || layout == {} do return

		vk.CmdBindPipeline(cmd, .GRAPHICS, pipeline)
		pc := PC_Debug_Lines {
			vertex_buffer_addr = addr,
			view_proj          = view_proj,
			vertex_count       = count,
		}
		vk.CmdPushConstants(
			cmd,
			layout,
			{.VERTEX, .FRAGMENT},
			0,
			u32(size_of(PC_Debug_Lines)),
			transmute([^]u8)&pc,
		)
		vk.CmdDraw(cmd, count, 1, 0, 0)
	}
}

