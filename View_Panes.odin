// Engine/src/Modules/BF_GPU/View_Panes.odin
//
// Split-view panes. The editor publishes an ordered list of viewport rects and
// cameras; the renderer appends one synthetic GPU camera per pane and records
// the scene + post chain once per pane inside the same frame. Each pane renders
// at the shared maximum pane extent and is blitted into its own swapchain rect,
// so arbitrary split ratios share one set of HDR/post targets.
package BF_GPU

import "core:math"
import "core:sync"
import vk "vendor:vulkan"
import Core "../../Core"
import ECS "../BF_ECS"
import mth "../../Core/BF_Math"

RENDER_MAX_VIEW_PANES :: 4

View_Pane_Raw :: struct {
	rect:       [4]f32,
	camera:     Core.Camera_Desc,
	debug_view: Core.Debug_View,
}

View_Pane_Frame :: struct {
	rect:       [4]f32,
	camera:     Core.Camera_Desc,
	debug_view: Core.Debug_View,
	entity:     u32,
	dense:      u32,
	valid:      bool,
}

@(private)
VIEW_PANES_STATE :: struct {
	lock:  sync.Mutex,
	count: u32,
	panes: [RENDER_MAX_VIEW_PANES]View_Pane_Raw,
}

@(private)
VIEW_PANES: VIEW_PANES_STATE

// Per-frame pane table resolved while the GPU camera pool is rebuilt.
@(private)
FRAME_VIEW_PANES: [RENDER_MAX_VIEW_PANES]View_Pane_Frame
@(private)
FRAME_VIEW_PANES_COUNT: u32

// Saved host state while view panes render, restored by the end pass so the
// next frame's upload/extraction sees the unmodified frame context.
@(private)
VIEW_SAVED_VALID: bool
@(private)
VIEW_SAVED_ACTIVE_CAMERA: u32
@(private)
VIEW_SAVED_DEBUG_VIEW: Core.Debug_View
@(private)
VIEW_SAVED_CLIP: [4]f32
@(private)
VIEW_SAVED_FRAME_CTX: Gpu_Frame_Global_Context
@(private)
VIEW_FRAME_CTX_SAVED: bool
@(private)
VIEW_RESTORE_NEEDED: bool

@(private = "file")
view_pane_rect_sanitize :: proc(rect: [4]f32) -> [4]f32 {
	r := rect
	if !(r[2] > 0) || !(r[3] > 0) do return {0, 0, 1, 1}
	if !(r[0] >= 0) || !(r[0] <= 1) do r[0] = 0
	if !(r[1] >= 0) || !(r[1] <= 1) do r[1] = 0
	if r[0] + r[2] > 1 do r[2] = 1 - r[0]
	if r[1] + r[3] > 1 do r[3] = 1 - r[1]
	if !(r[2] > 0) do r[2] = 1 - r[0]
	if !(r[3] > 0) do r[3] = 1 - r[1]
	return r
}

set_view_panes :: proc(panes: [^]Core.Renderer_View_Pane, count: u32) {
	was_active := view_panes_active()
	n := min(count, u32(RENDER_MAX_VIEW_PANES))
	if panes == nil do n = 0
	sync.mutex_lock(&VIEW_PANES.lock)
	VIEW_PANES.count = n
	for i in 0 ..< int(RENDER_MAX_VIEW_PANES) {
		if u32(i) >= n do break
		pane := panes[i]
		view := pane.debug_view
		if view > u8(Core.Debug_View.Splatmap) do view = u8(Core.Debug_View.Off)
		VIEW_PANES.panes[i] = View_Pane_Raw {
			rect       = view_pane_rect_sanitize(pane.rect),
			camera     = pane.camera,
			debug_view = Core.Debug_View(view),
		}
	}
	sync.mutex_unlock(&VIEW_PANES.lock)
	// Leaving multi-view must push the base frame context again even when the
	// host bytes match the upload cache (the device buffer was pane-patched).
	if was_active && n == 0 do view_panes_mark_base_restore()
}

view_panes_active :: proc() -> bool {
	sync.mutex_lock(&VIEW_PANES.lock)
	active := VIEW_PANES.count > 0
	sync.mutex_unlock(&VIEW_PANES.lock)
	return active
}


@(private)
view_panes_mark_base_restore :: proc() {
	VIEW_RESTORE_NEEDED = true
}

view_panes_consume_base_restore :: proc() -> bool {
	if !VIEW_RESTORE_NEEDED do return false
	VIEW_RESTORE_NEEDED = false
	return true
}

@(private)
view_panes_snapshot :: proc(out: ^[RENDER_MAX_VIEW_PANES]View_Pane_Raw) -> u32 {
	sync.mutex_lock(&VIEW_PANES.lock)
	n := VIEW_PANES.count
	for i in 0 ..< int(n) do out[i] = VIEW_PANES.panes[i]
	sync.mutex_unlock(&VIEW_PANES.lock)
	return n
}

// view_panes_target_extent returns the shared render-target extent when split
// panes are active. Each pane renders at the maximum pane size so one post
// chain target set serves every pane.
view_panes_target_extent :: proc(scaled_extent: vk.Extent2D) -> (vk.Extent2D, bool) {
	if scaled_extent.width == 0 || scaled_extent.height == 0 do return scaled_extent, false
	panes: [RENDER_MAX_VIEW_PANES]View_Pane_Raw
	n := view_panes_snapshot(&panes)
	if n == 0 do return scaled_extent, false
	max_w, max_h: u32
	for i in 0 ..< int(n) {
		r := panes[i].rect
		x0 := clamp(int(math.floor_f32(r[0] * f32(scaled_extent.width))), 0, int(scaled_extent.width))
		y0 := clamp(int(math.floor_f32(r[1] * f32(scaled_extent.height))), 0, int(scaled_extent.height))
		x1 := clamp(int(math.ceil_f32((r[0] + r[2]) * f32(scaled_extent.width))), 0, int(scaled_extent.width))
		y1 := clamp(int(math.ceil_f32((r[1] + r[3]) * f32(scaled_extent.height))), 0, int(scaled_extent.height))
		w := u32(max(x1 - x0, 0))
		h := u32(max(y1 - y0, 0))
		if w > max_w do max_w = w
		if h > max_h do max_h = h
	}
	if max_w == 0 || max_h == 0 do return scaled_extent, false
	return {max_w, max_h}, true
}

// view_panes_update_cameras snapshots the published panes and appends one
// synthetic camera per pane to the GPU camera pool. `base_entity` is one past
// the largest real camera entity so synthetic ids never collide.
view_panes_update_cameras :: proc(gpu: ^GPU_Scene, scene: ^Render_Scene, base_entity: u32) {
	panes: [RENDER_MAX_VIEW_PANES]View_Pane_Raw
	n := view_panes_snapshot(&panes)
	FRAME_VIEW_PANES_COUNT = n
	for i in 0 ..< int(RENDER_MAX_VIEW_PANES) {
		FRAME_VIEW_PANES[i] = {}
	}
	if n == 0 do return

	for i in 0 ..< int(n) {
		raw := panes[i]
		entity_id := base_entity + u32(i)
		desc := raw.camera
		up := desc.up
		if up == ([3]f32{}) do up = {0, 1, 0}
		desc.up = up
		if desc.position == desc.target do desc.target = desc.position + [3]f32{0, 0, -1}
		if desc.fov_y <= 0 do desc.fov_y = f32(math.PI / 3.0)
		if desc.near_plane <= 0 do desc.near_plane = 0.1
		if desc.far_plane <= desc.near_plane do desc.far_plane = desc.near_plane + 1000.0
		if desc.ortho_height <= 0 do desc.ortho_height = 10.0

		world := camera_world_from_desc(&desc)
		view := mth.MAT4_IDENTITY
		if inverse, ok := mat4_affine_inverse(world); ok do view = inverse
		aspect := desc.aspect
		if aspect <= 0 {
			aspect = (raw.rect[2] > 0 && raw.rect[3] > 0) ? raw.rect[2] / raw.rect[3] : 1.0
		}
		projection: mth.Mat4
		if desc.orthographic {
			projection = mat4_orthographic(desc.ortho_height, aspect, desc.near_plane, desc.far_plane)
		} else {
			projection = mat4_perspective(desc.fov_y, aspect, desc.near_plane, desc.far_plane)
		}
		render_camera := Render_Camera {
			entity                 = ECS.Entity{ix = int(entity_id)},
			transform_index        = INVALID_INDEX,
			projection             = desc.orthographic ? .Orthographic : .Perspective,
			view                   = view,
			projection_matrix      = projection,
			view_projection_matrix = mat4_mul(projection, view),
			near_plane             = desc.near_plane,
			far_plane              = desc.far_plane,
			width                  = 1,
			height                 = 1,
		}
		dense := u32(len(gpu.cameras.data))
		append(&gpu.cameras.data, gpu_camera_from_render_camera(render_camera))
		sparse_map_assign(&gpu.sparse.cameras, entity_id, dense)
		FRAME_VIEW_PANES[i] = View_Pane_Frame {
			rect       = raw.rect,
			camera     = desc,
			debug_view = raw.debug_view,
			entity     = entity_id,
			dense      = dense,
			valid      = true,
		}
	}
	gpu.cameras.dense_used = u32(len(gpu.cameras.data))
}

view_panes_frame_count :: proc() -> u32 {
	return FRAME_VIEW_PANES_COUNT
}

view_panes_frame_pane :: proc(index: u32) -> ^View_Pane_Frame {
	if index >= FRAME_VIEW_PANES_COUNT do return nil
	return &FRAME_VIEW_PANES[index]
}

// view_panes_frame_begin snapshots the host state the per-pane passes mutate.
// The frame context itself is captured on the first pane instead, because the
// upload pass updates buffer addresses and counters at record time.
view_panes_frame_begin :: proc(ctx: ^Frame_Context_State) {
	_ = ctx
	s := &BF_GPU_STATE.module
	VIEW_SAVED_ACTIVE_CAMERA = s.gpu.frame_active_camera
	VIEW_SAVED_DEBUG_VIEW = s.debug.view
	sync.mutex_lock(&SCENE_CLIP.lock)
	VIEW_SAVED_CLIP = SCENE_CLIP.rect
	sync.mutex_unlock(&SCENE_CLIP.lock)
	VIEW_FRAME_CTX_SAVED = false
	VIEW_SAVED_VALID = true
}

render_pass_view_begin :: proc(index: u32) -> Frame_Pass_Desc {
	return Frame_Pass_Desc {
		name       = "BF_GPU.ViewPane",
		phase      = .Frame,
		queue      = .Graphics,
		record     = render_record_view_begin,
		view_index = index,
	}
}

render_pass_view_end :: proc() -> Frame_Pass_Desc {
	return Frame_Pass_Desc {
		name   = "BF_GPU.ViewEnd",
		phase  = .Frame,
		queue  = .Graphics,
		record = render_record_view_end,
	}
}

@(private)
render_record_view_begin :: proc(rec: ^Frame_Recorder) -> bool {
	if rec == nil || rec.ctx == nil do return true
	pane := view_panes_frame_pane(rec.current_view_index)
	if pane == nil || !pane.valid do return true

	s := &BF_GPU_STATE.module
	s.gpu.frame_active_camera = pane.dense
	when ODIN_DEBUG {
		s.debug.view = pane.debug_view
	}

	// The 3D pass renders into this pane's swapchain rect; post chain targets
	// stay at the shared maximum pane extent.
	scene_clip_write(pane.rect)

	ctx := &rec.ctx.frame_ctx
	if !VIEW_FRAME_CTX_SAVED {
		VIEW_SAVED_FRAME_CTX = ctx^
		VIEW_FRAME_CTX_SAVED = true
	}
	ctx^ = VIEW_SAVED_FRAME_CTX
	ctx.active_camera_entity = pane.entity
	ctx.cull_camera_entity = pane.entity
	ctx.main_camera_entity = pane.entity
	ctx.active_camera_dense = pane.dense
	ctx.cull_camera_dense = pane.dense
	if ctx.cluster_near > 0 || ctx.cluster_far > 0 {
		near_z, far_z := forward_plus_cluster_range(&s.gpu)
		ctx.cluster_near = near_z
		ctx.cluster_far = far_z
	}

	cmd := frame_recorder_command_buffer(rec)
	if cmd == {} do return true
	entry := VULKAN_BUFFER_MAP[rec.ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].handle]
	if entry == nil || entry.buffer == {} do return true

	// The previous pane's shader reads must finish before this pane overwrites
	// the shared frame context.
	frame_recorder_buffer_barrier(
		cmd, entry.buffer, 0, vk.DeviceSize(size_of(Gpu_Frame_Global_Context)),
		{.COMPUTE_SHADER, .VERTEX_SHADER, .FRAGMENT_SHADER, .DRAW_INDIRECT},
		{.SHADER_READ, .INDIRECT_COMMAND_READ},
		{.TRANSFER}, {.TRANSFER_WRITE},
	)
	vk.CmdUpdateBuffer(
		cmd, entry.buffer, 0, vk.DeviceSize(size_of(Gpu_Frame_Global_Context)),
		rawptr(ctx),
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
render_record_view_end :: proc(rec: ^Frame_Recorder) -> bool {
	if rec == nil || rec.ctx == nil do return true
	if !VIEW_SAVED_VALID do return true
	s := &BF_GPU_STATE.module
	s.gpu.frame_active_camera = VIEW_SAVED_ACTIVE_CAMERA
	s.debug.view = VIEW_SAVED_DEBUG_VIEW
	rec.ctx.frame_ctx = VIEW_SAVED_FRAME_CTX
	scene_clip_write(VIEW_SAVED_CLIP)
	if cmd := frame_recorder_command_buffer(rec); cmd != {} && VIEW_FRAME_CTX_SAVED {
		entry := VULKAN_BUFFER_MAP[rec.ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].handle]
		if entry != nil && entry.buffer != {} {
			frame_recorder_buffer_barrier(
				cmd, entry.buffer, 0, vk.DeviceSize(size_of(Gpu_Frame_Global_Context)),
				{.COMPUTE_SHADER, .VERTEX_SHADER, .FRAGMENT_SHADER, .DRAW_INDIRECT},
				{.SHADER_READ, .INDIRECT_COMMAND_READ},
				{.TRANSFER}, {.TRANSFER_WRITE},
			)
			ctx := &rec.ctx.frame_ctx
			vk.CmdUpdateBuffer(
				cmd, entry.buffer, 0, vk.DeviceSize(size_of(Gpu_Frame_Global_Context)),
				rawptr(ctx),
			)
			frame_recorder_buffer_barrier(
				cmd, entry.buffer, 0, vk.DeviceSize(size_of(Gpu_Frame_Global_Context)),
				{.TRANSFER}, {.TRANSFER_WRITE},
				{.COMPUTE_SHADER, .VERTEX_SHADER, .FRAGMENT_SHADER, .DRAW_INDIRECT},
				{.SHADER_READ, .INDIRECT_COMMAND_READ},
			)
		}
	}
	VIEW_FRAME_CTX_SAVED = false
	VIEW_SAVED_VALID = false
	return true
}

// view_panes_debug_overlay_active reports whether the renderer should drive
// per-pane debug handling for the current frame.
view_panes_frame_active :: proc() -> bool {
	return FRAME_VIEW_PANES_COUNT > 0
}
