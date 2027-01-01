// BF_GPU/Debug_View.odin
//
// Debug visualization selection and recording. The selected view is exposed
// through the Renderer_Service_ABI; the geometry debug channel is pushed into
// Traditional.frag, the fullscreen views composite in Post_Chain, and this
// file owns the chunk-bounds line pass. Everything here is DEBUG-only.

package BF_GPU

import "base:runtime"
import "core:fmt"
import "core:log"
import "core:math"
import "core:mem"
import "core:os"
import "core:strconv"
import "core:strings"
import "core:sync"
import "core:thread"
import "core:time"
import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"
import mth "../../Core/BF_Math"
import "../../Core"

Debug_View :: Core.Debug_View
Renderer_Debug_Settings :: Core.Renderer_Debug_Settings

DEBUG_VIEW_ENV :: "BF_GPU_DEBUG_VIEW"

@(private)
TERRAIN_SHADOW_FAST_READ: bool
@(private)
TERRAIN_SHADOW_FAST_ENABLED: bool

// BF_GPU_TERRAIN_SHADOW_FAST=0 keeps Terrain.vert for the shadow cascades for
// same-build A/B runs.
@(private)
terrain_shadow_fast_enabled :: proc() -> bool {
	if !TERRAIN_SHADOW_FAST_READ {
		TERRAIN_SHADOW_FAST_READ = true
		TERRAIN_SHADOW_FAST_ENABLED = true
		if raw := os.get_env_alloc("BF_GPU_TERRAIN_SHADOW_FAST", context.temp_allocator); len(raw) > 0 {
			v := strings.to_lower(strings.trim_space(raw), context.temp_allocator)
			TERRAIN_SHADOW_FAST_ENABLED = !(v == "0" || v == "off" || v == "false")
		}
	}
	return TERRAIN_SHADOW_FAST_ENABLED
}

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
	.Unlit            = "Unlit",
	.CullingBounds    = "CullingBounds",
	.Splatmap         = "Splatmap",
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
	if out != nil do out^ = BF_GPU_STATE.module.debug
}

renderer_set_debug_view :: proc(view: Debug_View) {
	when ODIN_DEBUG {
		// Leaving the CullingBounds view releases the snapshot and the frozen
		// terrain cull, so switching views does not leave the terrain pinned.
		if view != .CullingBounds && BF_GPU_STATE.module.debug.view == .CullingBounds {
			CULLING_DEBUG_FROZEN = false
			CULLING_DEBUG_FREEZE_PENDING = false
		}
		BF_GPU_STATE.module.debug.view = view
	}
}

// CullingBounds debug capture. The snapshot holds the culling frustum corners
// and each instance's / terrain chunk's world AABB with its frustum state (and,
// for terrain, whether the Hi-Z pass rejected it), so it can be frozen while the
// editor camera flies around it.
@(private)
CULLING_DEBUG_MAX_BOXES :: 1024
// Terrain is a regular tile grid (up to 4096 chunks); sample every Nth chunk
// when it exceeds this cap so the cull shape stays readable and within the line
// buffer budget.
@(private)
CULLING_DEBUG_MAX_TERRAIN_BOXES :: 1536
@(private)
CULLING_DEBUG_BOX_CAP :: CULLING_DEBUG_MAX_BOXES + CULLING_DEBUG_MAX_TERRAIN_BOXES

@(private)
Culling_Debug_Box :: struct {
	min, max: mth.Vec3,
	// 0 = fully outside the frustum, 1 = straddling, 2 = fully inside.
	state:    u8,
	// 0 = instance, 1 = terrain chunk (drawn with a distinct palette).
	kind:     u8,
	// Terrain only: the chunk was rejected by the Hi-Z occlusion test, so it is
	// not drawn even though it is inside the frustum.
	occluded: bool,
	// Terrain only: the GPU cull did not submit this chunk at all (frustum or
	// view-distance culled), so it is not drawn. When the candidate readback is
	// unavailable this falls back to the CPU frustum test (wholly outside).
	culled:   bool,
}

@(private)
Culling_Debug_Snapshot :: struct {
	frustum: [8]mth.Vec3,
	valid:   bool,
	boxes:   [CULLING_DEBUG_BOX_CAP]Culling_Debug_Box,
	count:   int,
}

@(private)
CULLING_DEBUG_FROZEN: bool
@(private)
CULLING_DEBUG_SNAPSHOT: Culling_Debug_Snapshot
// A frozen copy captured on the rising edge of `frozen`. Kept separate from the
// live snapshot so a stray live capture can never clobber what is pinned.
@(private)
CULLING_DEBUG_FROZEN_SNAPSHOT: Culling_Debug_Snapshot
@(private)
CULLING_DEBUG_FREEZE_PENDING: bool

renderer_set_culling_debug_frozen :: proc(frozen: bool) {
	when ODIN_DEBUG {
		if frozen && !CULLING_DEBUG_FROZEN do CULLING_DEBUG_FREEZE_PENDING = true
		CULLING_DEBUG_FROZEN = frozen
	}
}

renderer_get_culling_debug_frozen :: proc() -> bool {
	when ODIN_DEBUG {
		return CULLING_DEBUG_FROZEN
	}
	return false
}


// frustum_corners_from_planes returns the eight frustum corners (near 0..3,
// far 4..7) by intersecting the plane triples. `inside` for each plane is
// dot(n, p) - w > 0, matching the culling shaders.
@(private)
frustum_corners_from_planes :: proc(planes: [6]mth.Vec4) -> [8]mth.Vec3 {
	corner :: #force_inline proc(a, b, c: mth.Vec4) -> mth.Vec3 {
		n2xc3 := mth.vec3_cross(mth.Vec3{b[0], b[1], b[2]}, mth.Vec3{c[0], c[1], c[2]})
		n3xc1 := mth.vec3_cross(mth.Vec3{c[0], c[1], c[2]}, mth.Vec3{a[0], a[1], a[2]})
		n1xc2 := mth.vec3_cross(mth.Vec3{a[0], a[1], a[2]}, mth.Vec3{b[0], b[1], b[2]})
		det := a[0] * n2xc3[0] + a[1] * n2xc3[1] + a[2] * n2xc3[2]
		if abs(det) < 1e-9 do return {0, 0, 0}
		inv := 1.0 / det
		return {
			(a[3] * n2xc3[0] + b[3] * n3xc1[0] + c[3] * n1xc2[0]) * inv,
			(a[3] * n2xc3[1] + b[3] * n3xc1[1] + c[3] * n1xc2[1]) * inv,
			(a[3] * n2xc3[2] + b[3] * n3xc1[2] + c[3] * n1xc2[2]) * inv,
		}
	}
	// planes: 0 left, 1 right, 2 bottom, 3 top, 4 near, 5 far.
	return [8]mth.Vec3 {
		corner(planes[4], planes[0], planes[2]),
		corner(planes[4], planes[1], planes[2]),
		corner(planes[4], planes[1], planes[3]),
		corner(planes[4], planes[0], planes[3]),
		corner(planes[5], planes[0], planes[2]),
		corner(planes[5], planes[1], planes[2]),
		corner(planes[5], planes[1], planes[3]),
		corner(planes[5], planes[0], planes[3]),
	}
}

// aabb_frustum_state mirrors TestAABBFrustum: 0 outside, 1 intersect, 2 inside.
@(private)
aabb_frustum_state :: proc{ aabb_frustum_state_planes, aabb_frustum_state_eye }

@(private)
aabb_frustum_state_eye :: proc(min, max, eye: mth.Vec3, planes: [6]mth.Vec4) -> u8 {
	// A box containing the camera is never frustum-culled, matching the shader.
	if eye.x >= min.x && eye.y >= min.y && eye.z >= min.z &&
	   eye.x <= max.x && eye.y <= max.y && eye.z <= max.z {
		return 2
	}
	return aabb_frustum_state_planes(min, max, planes)
}

@(private)
aabb_frustum_state_planes :: proc(min, max: mth.Vec3, planes: [6]mth.Vec4) -> u8 {
	extents := mth.Vec3{(max[0] - min[0]) * 0.5, (max[1] - min[1]) * 0.5, (max[2] - min[2]) * 0.5}
	center := mth.Vec3{(max[0] + min[0]) * 0.5, (max[1] + min[1]) * 0.5, (max[2] + min[2]) * 0.5}
	intersecting := false
	for plane in planes {
		r := abs(plane[0]) * extents[0] + abs(plane[1]) * extents[1] + abs(plane[2]) * extents[2]
		d := plane[0] * center[0] + plane[1] * center[1] + plane[2] * center[2] - plane[3]
		if d < -r do return 0
		if d < r do intersecting = true
	}
	return intersecting ? 1 : 2
}

// culling_debug_capture proc follows. Small coord -> visible map used to join the
// GPU candidate records (written during the cull) back to the CPU leaf boxes.
@(private)
CULL_DEBUG_VIS_MAP_SIZE :: 4096 // power of two > 2 * TERRAIN_CHUNK_CAP

@(private)
Cull_Debug_Vis_Map :: struct {
	keys: [CULL_DEBUG_VIS_MAP_SIZE]u64,
	vals: [CULL_DEBUG_VIS_MAP_SIZE]u8,
	used: [CULL_DEBUG_VIS_MAP_SIZE]bool,
}

@(private)
CULLING_DEBUG_VIS_MAP: Cull_Debug_Vis_Map

@(private)
cull_debug_key :: #force_inline proc(coord: [2]i32) -> u64 {
	return u64(transmute(u32)coord[0]) | (u64(transmute(u32)coord[1]) << 32)
}

@(private)
cull_debug_map_reset :: proc(m: ^Cull_Debug_Vis_Map) {
	for i in 0 ..< CULL_DEBUG_VIS_MAP_SIZE do m.used[i] = false
}

@(private)
cull_debug_map_put :: proc(m: ^Cull_Debug_Vis_Map, key: u64, value: u8) {
	h := int((key * u64(0x9E3779B97F4A7C15)) >> 52) & (CULL_DEBUG_VIS_MAP_SIZE - 1)
	for _ in 0 ..< CULL_DEBUG_VIS_MAP_SIZE {
		if !m.used[h] {
			m.used[h] = true
			m.keys[h] = key
			m.vals[h] = value
			return
		}
		if m.keys[h] == key {
			m.vals[h] = value
			return
		}
		h = (h + 1) & (CULL_DEBUG_VIS_MAP_SIZE - 1)
	}
}

@(private)
cull_debug_map_get :: proc(m: ^Cull_Debug_Vis_Map, key: u64) -> (value: u8, ok: bool) {
	h := int((key * u64(0x9E3779B97F4A7C15)) >> 52) & (CULL_DEBUG_VIS_MAP_SIZE - 1)
	for _ in 0 ..< CULL_DEBUG_VIS_MAP_SIZE {
		if !m.used[h] do return 0, false
		if m.keys[h] == key do return m.vals[h], true
		h = (h + 1) & (CULL_DEBUG_VIS_MAP_SIZE - 1)
	}
	return 0, false
}

// culling_debug_vis_map_fill loads one terrain instance's candidate records into
// the coord -> visible map. Record [TERRAIN_CHUNK_CAP] carries the live count, so
// stale records past it are ignored. Returns the number of candidate records.
@(private)
culling_debug_vis_map_fill :: proc(records: [^]Terrain_Cull_Debug_Record) -> (count: int) {
	cull_debug_map_reset(&CULLING_DEBUG_VIS_MAP)
	count = clamp(int(records[TERRAIN_CULL_DEBUG_COUNT_SLOT].coord[0]), 0, TERRAIN_CHUNK_CAP)
	for ci in 0 ..< count {
		rec := records[ci]
		cull_debug_map_put(&CULLING_DEBUG_VIS_MAP, cull_debug_key(rec.coord), u8(rec.visible))
	}
	return
}

@(private)
culling_debug_capture :: proc(snap: ^Culling_Debug_Snapshot) {
	gpu := &BF_GPU_STATE.module.gpu
	scene := &BF_GPU_STATE.module.scene
	snap.count = 0
	snap.valid = false

	camera_index := int(gpu.frame_active_camera)
	if camera_index < 0 || camera_index >= len(gpu.cameras.data) do return
	camera := &gpu.cameras.data[camera_index]

	snap.frustum = frustum_corners_from_planes(camera.frustum)
	snap.valid = true

	for &instance, slot in scene.instances {
		if .Live not_in instance.flags do continue
		if slot >= len(gpu.culling) do continue
		b := gpu.culling[slot].bounds
		if snap.count >= CULLING_DEBUG_MAX_BOXES do break
		snap.boxes[snap.count] = Culling_Debug_Box {
			min   = b.min,
			max   = b.max,
			state = aabb_frustum_state(b.min, b.max, mth.Vec3{camera.eye.x, camera.eye.y, camera.eye.z}, camera.frustum),
			kind  = 0,
		}
		snap.count += 1
	}

	// Terrain chunk AABBs, so the heightfield's cull shape is visible alongside
	// the instance boxes. The collector handles both the CPU-built chunk
	// descriptors and the GPU stateless build (which keeps no CPU descriptors).
	if terrain_mesh_active() && snap.count < CULLING_DEBUG_BOX_CAP {
		st := &DEBUG_STATE
		frame_slot := int(BF_GPU_STATE.vulkan.frame_index)
		debug_mapped: rawptr
		if frame_slot >= 0 && frame_slot < MAX_FRAMES_IN_FLIGHT {
			debug_mapped = st.terrain_cull_debug_mapped[frame_slot]
			if debug_mapped != nil {
				// GPU wrote this slot's records; make them visible to the CPU read.
				_ = vma.InvalidateAllocation(
					BF_GPU_STATE.vulkan.allocator,
					st.terrain_cull_debug_buffers[frame_slot].allocation,
					0,
					vk.DeviceSize(vk.WHOLE_SIZE),
				)
			}
		}
		tmp: [CULLING_DEBUG_MAX_TERRAIN_BOXES]Terrain_Debug_Box
		for inst in 0 ..< TERRAIN_MAX_INSTANCES {
			if snap.count >= CULLING_DEBUG_BOX_CAP do break
			remaining := min(CULLING_DEBUG_BOX_CAP - snap.count, CULLING_DEBUG_MAX_TERRAIN_BOXES)
			n := terrain_debug_collect_chunks(&TERRAIN_MESHES[inst], camera.eye.x, camera.eye.z, tmp[:remaining])

			// Join this instance's GPU candidate records (chunk coord + Hi-Z survivor
			// flag) to the CPU leaf boxes by coord. The record buffer was written by
			// the cull passes; if it is unavailable the boxes stay frustum-only.
			have_vis := false
			readback_count := 0
			if debug_mapped != nil {
				records := cast([^]Terrain_Cull_Debug_Record)rawptr(
					uintptr(debug_mapped) + uintptr(terrain_instance_offset(TERRAIN_CULL_DEBUG_BYTES, inst)),
				)
				readback_count = culling_debug_vis_map_fill(records)
				have_vis = readback_count > 0
			}

			matched := 0
			outside := 0
			for bi in 0 ..< n {
				if snap.count >= CULLING_DEBUG_BOX_CAP do break
				b := tmp[bi]
				state := aabb_frustum_state(b.min, b.max, mth.Vec3{camera.eye.x, camera.eye.y, camera.eye.z}, camera.frustum)
				if state == 0 do outside += 1
				occluded := false
				culled := false
				if have_vis {
					if vis, ok := cull_debug_map_get(&CULLING_DEBUG_VIS_MAP, cull_debug_key(b.coord)); ok {
						matched += 1
						occluded = vis == 0
					} else {
						// The GPU cull never emitted this leaf: it failed the frustum or
						// view-distance test, so it is not drawn.
						culled = true
					}
				} else {
					// No candidate readback: report what the CPU frustum test already
					// knows. A leaf wholly outside cannot have been submitted, so mark it
					// culled instead of painting every box as drawn (which made the overlay
					// lie about the frustum result and looked like the whole terrain drew).
					culled = state == 0
				}
				snap.boxes[snap.count] = Culling_Debug_Box {
					min      = b.min,
					max      = b.max,
					state    = state,
					kind     = 1,
					occluded = occluded,
					culled   = culled,
				}
				snap.count += 1
			}

			// BF_GPU_TERRAIN_PROBE: show whether the readback is live and whether
			// the GPU keeps leaves the CPU frustum test rejects (a frustum data/flag
			// bug) versus dropping them (working cull, overlay-only symptom).
			if terrain_probe_enabled() && inst == 0 &&
			   (BF_GPU_STATE.module.frame_ctx.frame_idx % 60) == 0 {
				fmt.printfln(
					"[BF_GPU/CULLDBG] frame=%d mapped=%v readback=%d boxes=%d matched=%d outside=%d",
					BF_GPU_STATE.module.frame_ctx.frame_idx, debug_mapped != nil,
					readback_count, n, matched, outside,
				)
			}
		}
	}
}

renderer_set_debug_settings :: proc(settings: ^Renderer_Debug_Settings) {
	if settings == nil do return
	when ODIN_DEBUG {
		BF_GPU_STATE.module.debug = settings^
	}
}

renderer_get_debug_view :: proc() -> Debug_View {
	return BF_GPU_STATE.module.debug.view
}

// View classification (used by the geometry and post passes).

// debug_view_geometry_code is the value pushed to Traditional.frag: the
// Debug_View ordinal for the fragment-shading views and 0 otherwise.
debug_view_geometry_code :: proc() -> u32 {
	when ODIN_DEBUG {
		#partial switch BF_GPU_STATE.module.debug.view {
		case .Wireframe:
			// Degrade to normal shading when the driver lacks fillModeNonSolid.
			return debug_wireframe_pipeline_available() ? u32(BF_GPU_STATE.module.debug.view) : 0
		case .Normals, .Albedo, .Metallic, .Roughness, .LOD, .Unlit:
			return u32(BF_GPU_STATE.module.debug.view)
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
		#partial switch BF_GPU_STATE.module.debug.view {
		case .Wireframe:
			return debug_wireframe_pipeline_available()
		case .Normals, .Albedo, .Metallic, .Roughness, .LOD, .Unlit:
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
		if BF_GPU_STATE.module.debug.view == .Wireframe && !debug_wireframe_pipeline_available() {
			return 0
		}
		if BF_GPU_STATE.module.debug.view == .Overdraw && !debug_overdraw_available() {
			return 0
		}
		return u32(BF_GPU_STATE.module.debug.view)
	}
	return 0
}

debug_overdraw_available :: proc() -> bool {
	when ODIN_DEBUG {
		return BF_GPU_STATE.vulkan.post_chain.overdraw.image != {} &&
			VULKAN_TRADITIONAL_STATE.pipeline_overdraw != nil
	}
	return false
}

debug_overdraw_active :: proc() -> bool {
	when ODIN_DEBUG {
		return BF_GPU_STATE.module.debug.view == .Overdraw && debug_overdraw_available()
	}
	return false
}

// terrain_wireframe_available reports whether the terrain surface has a line
// pipeline. It is created lazily with the prototype surface pipeline.
terrain_wireframe_available :: proc() -> bool {
	when ODIN_DEBUG {
		return DEBUG_STATE.terrain_wireframe_pipeline != nil
	}
	return false
}

// terrain_debug_code is the geometry ordinal the terrain surface shader branches
// on. Wireframe degrades to lit shading when the line pipeline is unavailable;
// the screen-space/complexity views are handled by the composite and leave the
// surface lit.
@(private)
terrain_debug_code :: proc() -> u32 {
	when ODIN_DEBUG {
		#partial switch BF_GPU_STATE.module.debug.view {
		case .Wireframe:
			return terrain_wireframe_available() ? 1 : 0
		case .Normals, .Albedo, .Metallic, .Roughness, .LOD, .Unlit, .Splatmap:
			return u32(BF_GPU_STATE.module.debug.view)
		case:
			return 0
		}
	}
	return 0
}

// Chunk-bounds line pass.

// Sized for the CullingBounds snapshot: up to CULLING_DEBUG_BOX_CAP boxes (24
// vertices each) plus the frustum and editor overlay lines.
DEBUG_LINE_MAX_VERTICES :: 81920
DEBUG_LINE_VERTEX_BYTES :: vk.DeviceSize(size_of(Debug_Line_Vertex) * DEBUG_LINE_MAX_VERTICES)

Debug_Line_Vertex :: struct {
	position: [4]f32,
	color:    [4]f32,
}

// The solid editor mesh (currently the terrain surface) shares the line vertex
// layout and the line shaders; only the pipeline topology and depth state
// differ. It gets its own, larger buffer so a heightfield is not capped by the
// line budget.
TERRAIN_MESH_MAX_VERTICES :: 131072
TERRAIN_MESH_VERTEX_BYTES :: vk.DeviceSize(size_of(Debug_Line_Vertex) * TERRAIN_MESH_MAX_VERTICES)

// Preview overlay meshes use the textured preview pipeline instead of the
// terrain material. All extra layers share one buffer per frame slot,
// concatenated at record time.
PREVIEW_MESH_MAX_VERTICES :: 131072
PREVIEW_MESH_VERTEX_BYTES :: vk.DeviceSize(size_of(Core.Overlay_Preview_Vertex) * PREVIEW_MESH_MAX_VERTICES)

// Preview textures are resampled to a fixed square size in a single packed
// RGBA8 texel buffer; vertex texture indexes are 1-based into the list.
PREVIEW_TEXTURE_SIZE :: 256
PREVIEW_TEXTURE_MAX_COUNT :: 8
PREVIEW_TEXTURE_TEXELS :: PREVIEW_TEXTURE_MAX_COUNT * PREVIEW_TEXTURE_SIZE * PREVIEW_TEXTURE_SIZE
PREVIEW_TEXTURE_BYTES :: vk.DeviceSize(size_of(u32) * PREVIEW_TEXTURE_TEXELS)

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

// PC_Preview_Mesh mirrors Shaders/Passes/Debug/PreviewMesh.{vert,frag}.
PC_Preview_Mesh :: struct {
	vertex_buffer_addr:  u64,
	texture_buffer_addr: u64,
	view_proj:           mth.Mat4,
	vertex_count:        u32,
	texture_count:       u32,
	texture_size:        u32,
	pad:                 u32,
}

#assert(size_of(PC_Preview_Mesh) == 96)
#assert(size_of(Core.Overlay_Preview_Vertex) == 48)

// Terrain_Draw_Params mirrors the TerrainParamsBuffer block read by
// Terrain.vert / Terrain.frag (and the generated terrain fragments). It lives
// in the per-frame scratch buffer so the push constant only carries addresses.
Terrain_Draw_Params :: struct {
	eye_xy:     [2]f32,
	eye_z:      f32,
	debug_view: u32,
	view_proj:  mth.Mat4,
	// Packed material: xyz base colour, w grid spacing (m).
	material0:  [4]f32,
	// x grid strength, yzw sun direction (normalized).
	material1:  [4]f32,
}

#assert(size_of(Terrain_Draw_Params) == 112)

// PC_Terrain mirrors Shaders/Passes/Terrain/{Terrain.vert,Terrain.frag}: the
// device address of the Terrain_Root header plus the scratch pointer to the
// per-draw camera/material block. TerrainDepth/TerrainOverdraw/TerrainThermal
// only declare the leading root reference.
PC_Terrain :: struct {
	terrain_buffer_addr: u64,
	params_addr:         u64,
}

#assert(size_of(PC_Terrain) == 16)

// Terrain material values. The level extension sets these from the authored
// terrain (base colour, prototype grid); the surface pipeline reads them when
// it records. Values only: the bucket selects the pipeline, so a material never
// creates a variant.
@(private)
Terrain_Material :: struct {
	lock:          sync.Mutex,
	base_color:    [3]f32,
	grid_spacing:  f32,
	grid_strength: f32,
}

@(private)
TERRAIN_MATERIAL := Terrain_Material {
	base_color    = {0.94, 0.90, 0.62},
	grid_spacing  = 2.0,
	grid_strength = 0.35,
}

set_terrain_material :: proc(base_color: [3]f32, grid_spacing, grid_strength: f32) {
	sync.mutex_lock(&TERRAIN_MATERIAL.lock)
	TERRAIN_MATERIAL.base_color = base_color
	TERRAIN_MATERIAL.grid_spacing = max(grid_spacing, 0.001)
	TERRAIN_MATERIAL.grid_strength = clamp(grid_strength, 0, 1)
	sync.mutex_unlock(&TERRAIN_MATERIAL.lock)
}

@(private)
terrain_material_snapshot :: proc(out: ^Terrain_Material) {
	sync.mutex_lock(&TERRAIN_MATERIAL.lock)
	out.base_color = TERRAIN_MATERIAL.base_color
	out.grid_spacing = TERRAIN_MATERIAL.grid_spacing
	out.grid_strength = TERRAIN_MATERIAL.grid_strength
	sync.mutex_unlock(&TERRAIN_MATERIAL.lock)
}

// The sun direction the prototype surface shades against; normalized from
// (0.42, 0.78, 0.46).
@(private)
TERRAIN_SUN := [3]f32{0.4208, 0.7814, 0.4608}

// Generated terrain shader state. The editor lowers a material graph to GLSL and
// publishes it through the renderer service; the render thread consumes it in
// terrain_mesh_record, writes it to the shader cache and rebuilds the Terrain
// pipeline. A failed compile keeps the previous surface. A fixed buffer avoids
// allocator ownership across the DLL/service boundary.
TERRAIN_GENERATED_MAX :: 64 * 1024

@(private)
Terrain_Generated :: struct {
	lock:          sync.Mutex,
	pending:       bool,
	// reset_pending asks the render thread to drop a generated graph shader and
	// return to the prototype surface. It wins over a pending apply.
	reset_pending: bool,
	length:        int,
	buffer:        [TERRAIN_GENERATED_MAX]u8,
	// depth_length/depth_buffer hold the depth-only sibling used by the Hi-Z
	// prepass, so alpha-tested terrain discards the same texels there.
	depth_length:  int,
	depth_buffer:  [TERRAIN_GENERATED_MAX]u8,

	// Async compilation: the editor can publish a graph shader while the render
	// thread is mid-frame. A worker runs glslang off-thread and hands back
	// SPIR-V; the render thread only creates the shader modules and pipelines.
	generation:       u64,
	thread:           ^thread.Thread,
	stop:             bool,
	work_requested:   bool,
	result_ready:     bool,
	result_generation: u64,
	result_frag_spirv: []u32,
	result_frag_path:  string,
	result_frag_ok:    bool,
	result_depth_spirv: []u32,
	result_depth_path:  string,
	result_depth_ok:    bool,
	// The depth fragment reads v_normal/v_macro_normal, so the shadow pipeline
	// must use Terrain.vert instead of TerrainShadow.vert (which skips them).
	result_depth_normals: bool,
	result_early_spirv: []u32,
	result_early_path:  string,
	result_early_ok:    bool,
}

@(private)
TERRAIN_GENERATED := Terrain_Generated{}

terrain_set_generated_source :: proc(source: string) -> bool {
	if len(source) == 0 do return false
	n := min(len(source), TERRAIN_GENERATED_MAX)
	sync.mutex_lock(&TERRAIN_GENERATED.lock)
	for i in 0 ..< n do TERRAIN_GENERATED.buffer[i] = source[i]
	TERRAIN_GENERATED.length = n
	TERRAIN_GENERATED.pending = true
	TERRAIN_GENERATED.reset_pending = false
	TERRAIN_GENERATED.generation += 1
	sync.atomic_store(&TERRAIN_GENERATED.work_requested, true)
	sync.mutex_unlock(&TERRAIN_GENERATED.lock)
	return true
}

// terrain_set_generated_depth_source queues the depth-only sibling. Call it
// before terrain_set_generated_source so the surface setter flips `pending`
// after both buffers are up to date.
terrain_set_generated_depth_source :: proc(source: string) -> bool {
	if len(source) == 0 do return false
	n := min(len(source), TERRAIN_GENERATED_MAX)
	sync.mutex_lock(&TERRAIN_GENERATED.lock)
	for i in 0 ..< n do TERRAIN_GENERATED.depth_buffer[i] = source[i]
	TERRAIN_GENERATED.depth_length = n
	sync.mutex_unlock(&TERRAIN_GENERATED.lock)
	return true
}

// terrain_use_prototype asks the render thread// terrain_use_prototype asks the render thread to switch the terrain surface
// back to the built-in prototype shader after a graph material was applied.
terrain_use_prototype :: proc() {
	sync.mutex_lock(&TERRAIN_GENERATED.lock)
	TERRAIN_GENERATED.reset_pending = true
	TERRAIN_GENERATED.pending = false
	TERRAIN_GENERATED.generation += 1
	sync.mutex_unlock(&TERRAIN_GENERATED.lock)
	sync.atomic_store(&TERRAIN_GENERATED.work_requested, false)
}

@(private)
terrain_generated_result_free_locked :: proc(g: ^Terrain_Generated) {
	if g.result_frag_spirv != nil do delete(g.result_frag_spirv, runtime.heap_allocator())
	if g.result_depth_spirv != nil do delete(g.result_depth_spirv, runtime.heap_allocator())
	if g.result_early_spirv != nil do delete(g.result_early_spirv, runtime.heap_allocator())
	if g.result_frag_path != "" do delete(g.result_frag_path, runtime.heap_allocator())
	if g.result_depth_path != "" do delete(g.result_depth_path, runtime.heap_allocator())
	if g.result_early_path != "" do delete(g.result_early_path, runtime.heap_allocator())
	g.result_frag_spirv = nil
	g.result_depth_spirv = nil
	g.result_early_spirv = nil
	g.result_frag_path = ""
	g.result_depth_path = ""
	g.result_early_path = ""
	g.result_ready = false
	g.result_frag_ok = false
	g.result_depth_ok = false
	g.result_early_ok = false
	g.result_depth_normals = false
	g.result_generation = 0
}

@(private)
terrain_generated_async_init :: proc() {
	sync.atomic_store(&TERRAIN_GENERATED.stop, false)
	if TERRAIN_GENERATED.thread == nil {
		TERRAIN_GENERATED.thread = thread.create_and_start_with_poly_data(
			&TERRAIN_GENERATED,
			terrain_generated_worker,
			name = "BF_GPU.TerrainShader",
		)
	}
}

@(private)
terrain_generated_async_shutdown :: proc() {
	t := TERRAIN_GENERATED.thread
	if t != nil {
		sync.atomic_store(&TERRAIN_GENERATED.stop, true)
		thread.join(t)
		thread.destroy(t)
		TERRAIN_GENERATED.thread = nil
	}
	sync.mutex_lock(&TERRAIN_GENERATED.lock)
	terrain_generated_result_free_locked(&TERRAIN_GENERATED)
	TERRAIN_GENERATED.pending = false
	TERRAIN_GENERATED.reset_pending = false
	sync.atomic_store(&TERRAIN_GENERATED.work_requested, false)
	sync.mutex_unlock(&TERRAIN_GENERATED.lock)
}

@(private)
terrain_compile_generated_spirv :: proc(
	source: string, stage: Shader_Stage, tag: string,
) -> (spirv: []u32, path: string, ok: bool) {
	dir, dir_err := os.temp_directory(context.temp_allocator)
	if dir_err != nil || dir == "" do dir = "."

	hash := u64(14695981039346656037)
	for i in 0 ..< len(source) {
		hash = (hash ~ u64(source[i])) * 1099511628211
	}
	sb := strings.builder_make(runtime.heap_allocator())
	fmt.sbprintf(&sb, "%s/bf_%s_%016x.frag", dir, tag, hash)
	path = strings.to_string(sb)
	if err := os.write_entire_file(path, transmute([]byte)source); err != nil {
		log.errorf("[BF_GPU/Vulkan] terrain: could not write generated shader: %v", err)
		delete(path, runtime.heap_allocator())
		return nil, "", false
	}
	words, words_ok := vulkan_compile_glsl_to_spirv(path, stage, "", runtime.heap_allocator())
	if !words_ok {
		delete(path, runtime.heap_allocator())
		return nil, "", false
	}
	return words, path, true
}

// terrain_early_fragment_source injects early_fragment_tests into an already
// emitted graph surface shader. It goes after the prologue's #extension and
// #include directives so those stay ahead of the layout qualifier.
@(private)
terrain_early_fragment_source :: proc(source: string) -> string {
	if strings.index(source, "early_fragment_tests") >= 0 {
		return strings.clone(source, runtime.heap_allocator())
	}
	marker := "#include \"Includes/Common/TerrainLighting.glsl\""
	idx := strings.index(source, marker)
	if idx < 0 {
		marker = "#version 460"
		idx = strings.index(source, marker)
	}
	insert_at := 0
	if idx >= 0 {
		nl := strings.index(source[idx:], "\n")
		insert_at = nl >= 0 ? idx + nl + 1 : len(source)
	}
	return strings.concatenate(
		{source[:insert_at], "layout(early_fragment_tests) in;\n", source[insert_at:]},
		runtime.heap_allocator(),
	)
}

@(private)
terrain_generated_worker :: proc(g: ^Terrain_Generated) {
	context = runtime.default_context()
	context.allocator = runtime.heap_allocator()
	for !sync.atomic_load(&g.stop) {
		if !sync.atomic_load(&g.work_requested) {
			time.sleep(8 * time.Millisecond)
			continue
		}
		sync.atomic_store(&g.work_requested, false)
		sync.mutex_lock(&g.lock)
		if g.reset_pending || !g.pending {
			sync.mutex_unlock(&g.lock)
			continue
		}
		gen := g.generation
		source := strings.clone(string(g.buffer[:g.length]), runtime.heap_allocator())
		depth := ""
		if g.depth_length > 0 do depth = strings.clone(string(g.depth_buffer[:g.depth_length]), runtime.heap_allocator())
		// Generated depth fragments from older maps declare the full Terrain.vert
		// interface; only a fragment that actually reads normals needs it.
		depth_normals := strings.contains(depth, "v_normal") || strings.contains(depth, "v_macro_normal")
		sync.mutex_unlock(&g.lock)

		frag_spirv, frag_path, frag_ok := terrain_compile_generated_spirv(source, .Fragment, "terrain")
		early_spirv: []u32
		early_path := ""
		early_ok := false
		if frag_ok && !sync.atomic_load(&g.stop) {
			early_source := terrain_early_fragment_source(source)
			early_spirv, early_path, early_ok = terrain_compile_generated_spirv(
				early_source, .Fragment, "terrain_early",
			)
			delete(early_source, runtime.heap_allocator())
		}
		depth_spirv: []u32
		depth_path := ""
		depth_ok := false
		if len(depth) > 0 && !sync.atomic_load(&g.stop) {
			depth_spirv, depth_path, depth_ok = terrain_compile_generated_spirv(depth, .Fragment, "terrain_depth")
		}
		delete(source, runtime.heap_allocator())
		if len(depth) > 0 do delete(depth, runtime.heap_allocator())

		sync.mutex_lock(&g.lock)
		if gen == g.generation && !g.reset_pending && g.pending && !sync.atomic_load(&g.stop) {
			terrain_generated_result_free_locked(g)
			g.result_frag_spirv = frag_spirv
			g.result_frag_path = frag_path
			g.result_frag_ok = frag_ok
			g.result_early_spirv = early_spirv
			g.result_early_path = early_path
			g.result_early_ok = early_ok
			g.result_depth_spirv = depth_spirv
			g.result_depth_path = depth_path
			g.result_depth_ok = depth_ok
			g.result_depth_normals = depth_normals
			g.result_generation = gen
			g.result_ready = true
		} else {
			if frag_spirv != nil do delete(frag_spirv, runtime.heap_allocator())
			if early_spirv != nil do delete(early_spirv, runtime.heap_allocator())
			if depth_spirv != nil do delete(depth_spirv, runtime.heap_allocator())
			if frag_path != "" do delete(frag_path, runtime.heap_allocator())
			if early_path != "" do delete(early_path, runtime.heap_allocator())
			if depth_path != "" do delete(depth_path, runtime.heap_allocator())
		}
		sync.mutex_unlock(&g.lock)
	}
}

// compile_generated_glsl writes source to the OS temp directory under a
// content-hashed name and compiles it through the same glslang seam as a
// checked-in shader, so the runtime needs no second compiler path.
@(private)
compile_generated_glsl :: proc(source: string, stage: cstring, tag: string) -> rawptr {
	dir, dir_err := os.temp_directory(context.temp_allocator)
	if dir_err != nil do dir = "."
	if dir == "" do dir = "."

	hash := u64(14695981039346656037)
	for i in 0 ..< len(source) {
		hash = (hash ~ u64(source[i])) * 1099511628211
	}
	path := fmt.tprintf("%s/bf_%s_%016x.frag", dir, tag, hash)
	if err := os.write_entire_file(path, transmute([]byte)source); err != nil {
		log.errorf("[BF_GPU/Vulkan] terrain: could not write generated shader: %v", err)
		return nil
	}
	cpath := strings.clone_to_cstring(path, context.temp_allocator)
	return vulkan_backend_compile_shader_impl(cpath, stage)
}

// Old generated pipelines may still be referenced by an in-flight submission.
// Retire them against the graphics timeline instead of draining the queue so
// editing a material never blocks on vkDeviceWaitIdle.
TERRAIN_RETIRED_MAX :: 16

@(private)
terrain_flush_retired_pipelines :: proc() {
	st := &DEBUG_STATE
	if st.terrain_retired_count <= 0 do return
	completed := vulkan_graphics_timeline_counter()
	i := 0
	for i < st.terrain_retired_count {
		if st.terrain_retired_tags[i] <= completed {
			vulkan_backend_destroy_pipeline_impl(st.terrain_retired_pipelines[i])
			last := st.terrain_retired_count - 1
			st.terrain_retired_pipelines[i] = st.terrain_retired_pipelines[last]
			st.terrain_retired_tags[i] = st.terrain_retired_tags[last]
			st.terrain_retired_count -= 1
		} else {
			i += 1
		}
	}
}

@(private)
terrain_retire_pipeline :: proc(p: rawptr) {
	if p == nil do return
	st := &DEBUG_STATE
	terrain_flush_retired_pipelines()
	tag := BF_GPU_STATE.vulkan.graphics_timeline_value
	if st.terrain_retired_count >= TERRAIN_RETIRED_MAX {
		// More pending swaps than the ring holds: drain once rather than leak.
		if BF_GPU_STATE.vulkan.device != nil {
			_ = vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)
		}
		terrain_destroy_retired_pipelines_now()
	}
	st.terrain_retired_pipelines[st.terrain_retired_count] = p
	st.terrain_retired_tags[st.terrain_retired_count] = tag
	st.terrain_retired_count += 1
}

@(private)
terrain_destroy_retired_pipelines_now :: proc() {
	st := &DEBUG_STATE
	for i in 0 ..< st.terrain_retired_count {
		if st.terrain_retired_pipelines[i] != nil {
			vulkan_backend_destroy_pipeline_impl(st.terrain_retired_pipelines[i])
		}
		st.terrain_retired_pipelines[i] = nil
		st.terrain_retired_tags[i] = 0
	}
	st.terrain_retired_count = 0
}

// terrain_build_generated_from_spirv creates the shader modules and pipelines
// from SPIR-V compiled by the worker, then swaps them in. Superseded pipelines
// are retired against the graphics timeline instead of stalling the queue.
@(private)
terrain_build_generated_from_spirv :: proc(
	frag_spirv: []u32, frag_path: string,
	early_spirv: []u32, early_path: string,
	depth_spirv: []u32, depth_path: string,
	depth_normals: bool,
) -> bool {
	st := &DEBUG_STATE
	if st.terrain_vertex_shader == nil do return false

	frag_canonical, frag_path_ok := vulkan_resolve_shader_path(frag_path)
	if !frag_path_ok do return false
	frag := vulkan_register_spirv_shader(frag_canonical, .Fragment, frag_spirv)
	if frag == nil do return false

	early_frag: rawptr
	if len(early_path) > 0 && len(early_spirv) > 0 {
		if early_canonical, early_path_ok := vulkan_resolve_shader_path(early_path); early_path_ok {
			early_frag = vulkan_register_spirv_shader(early_canonical, .Fragment, early_spirv)
		}
	}

	depth_frag: rawptr
	if len(depth_path) > 0 && len(depth_spirv) > 0 {
		if depth_canonical, depth_path_ok := vulkan_resolve_shader_path(depth_path); depth_path_ok {
			depth_frag = vulkan_register_spirv_shader(depth_canonical, .Fragment, depth_spirv)
		}
	}

	formats := [1]vk.Format{BF_GPU_STATE.vulkan.post_chain.hdr.format}
	desc := terrain_generated_pipeline_desc(st.terrain_vertex_shader, frag, formats[:])

	pipeline := vulkan_create_graphics_pipeline(&desc)
	if pipeline == nil {
		vulkan_backend_destroy_shader_impl(frag)
		if early_frag != nil do vulkan_backend_destroy_shader_impl(early_frag)
		if depth_frag != nil do vulkan_backend_destroy_shader_impl(depth_frag)
		log.warn("[BF_GPU/Vulkan] terrain: generated pipeline build failed; keeping the current surface")
		return false
	}

	// No-depth early-fragment-test sibling for the Hi-Z prepass reuse path.
	early_pipeline: rawptr
	if early_frag != nil {
		edesc := desc
		edesc.name            = "BF_GPU.Terrain.Generated.NoDepth"
		edesc.fragment_shader = early_frag
		edesc.depth_write     = false
		early_pipeline = vulkan_create_graphics_pipeline(&edesc)
		if early_pipeline == nil {
			vulkan_backend_destroy_shader_impl(early_frag)
			early_frag = nil
			log.warn("[BF_GPU/Vulkan] terrain: generated no-depth pipeline build failed; keeping the writing surface")
		}
	}

	// Depth-only sibling for the Hi-Z prepass. It matches the generated surface
	// bias/compare so the prepass and the shading pass agree on every texel, and
	// it shares the bindless layout for the opacity-mask texture fetch.
	depth_pipeline: rawptr
	shadow_pipeline: rawptr
	if depth_frag != nil {
		ddesc := desc
		ddesc.name            = "BF_GPU.Terrain.GeneratedDepth"
		ddesc.fragment_shader = depth_frag
		ddesc.color_formats   = nil
		ddesc.depth_compare   = .LESS
		ddesc.samples         = 1
		depth_pipeline = vulkan_create_graphics_pipeline(&ddesc)
		if depth_pipeline == nil {
			vulkan_backend_destroy_shader_impl(depth_frag)
			depth_frag = nil
			log.warn("[BF_GPU/Vulkan] terrain: generated depth pipeline build failed; keeping the prototype prepass")
		}
		sdesc := ddesc
		sdesc.name         = "BF_GPU.Terrain.GeneratedShadow"
		if st.terrain_shadow_vertex_shader != nil && !depth_normals {
			sdesc.vertex_shader = st.terrain_shadow_vertex_shader
		}
		sdesc.depth_format = .D24_UNORM_S8_UINT
		sdesc.depth_compare = .LESS
		sdesc.depth_bias_constant = 1.0
		sdesc.depth_bias_slope = 1.0
		if depth_pipeline != nil {
			shadow_pipeline = vulkan_create_graphics_pipeline(&sdesc)
			if shadow_pipeline == nil {
				log.warn("[BF_GPU/Vulkan] terrain: generated shadow pipeline build failed; shadow pass keeps prototype")
			}
		}
	}

	// The old pipelines may still be referenced by in-flight submissions; retire
	// them against the graphics timeline instead of draining the device.
	// Re-applying the same generated source hits the shader and pipeline caches,
	// returning the existing entries. Retiring them here would make the stored
	// handles dangle; only retire pipelines that were actually replaced.
	if st.terrain_generated_pipeline != nil && st.terrain_generated_pipeline != pipeline {
		terrain_retire_pipeline(st.terrain_generated_pipeline)
	}
	if st.terrain_generated_early_pipeline != nil && st.terrain_generated_early_pipeline != early_pipeline {
		terrain_retire_pipeline(st.terrain_generated_early_pipeline)
	}
	if st.terrain_generated_depth_pipeline != nil && st.terrain_generated_depth_pipeline != depth_pipeline {
		terrain_retire_pipeline(st.terrain_generated_depth_pipeline)
	}
	if st.terrain_generated_shadow_pipeline != nil && st.terrain_generated_shadow_pipeline != shadow_pipeline {
		terrain_retire_pipeline(st.terrain_generated_shadow_pipeline)
	}
	// Shader modules are not referenced by the created pipelines; safe to drop now.
	if st.terrain_generated_fragment != nil do vulkan_backend_destroy_shader_impl(st.terrain_generated_fragment)
	if st.terrain_generated_early_fragment != nil do vulkan_backend_destroy_shader_impl(st.terrain_generated_early_fragment)
	if st.terrain_generated_depth_fragment != nil do vulkan_backend_destroy_shader_impl(st.terrain_generated_depth_fragment)
	st.terrain_generated_pipeline = pipeline
	st.terrain_generated_fragment = frag
	st.terrain_generated_early_pipeline = early_pipeline
	st.terrain_generated_early_fragment = early_frag
	st.terrain_generated_depth_pipeline = depth_pipeline
	st.terrain_generated_depth_fragment = depth_frag
	st.terrain_generated_shadow_pipeline = shadow_pipeline
	st.terrain_generated = true
	log.info("[BF_GPU/Vulkan] terrain: graph material applied")
	return true
}

@(private)
terrain_consume_generated :: proc() {
	sync.mutex_lock(&TERRAIN_GENERATED.lock)
	defer sync.mutex_unlock(&TERRAIN_GENERATED.lock)

	st := &DEBUG_STATE
	terrain_flush_retired_pipelines()
	if TERRAIN_GENERATED.reset_pending {
		TERRAIN_GENERATED.reset_pending = false
		TERRAIN_GENERATED.pending = false
		terrain_generated_result_free_locked(&TERRAIN_GENERATED)
		if st.terrain_generated {
			if st.terrain_generated_pipeline != nil {
				terrain_retire_pipeline(st.terrain_generated_pipeline)
				st.terrain_generated_pipeline = nil
			}
			if st.terrain_generated_fragment != nil {
				vulkan_backend_destroy_shader_impl(st.terrain_generated_fragment)
				st.terrain_generated_fragment = nil
			}
			if st.terrain_generated_early_pipeline != nil {
				terrain_retire_pipeline(st.terrain_generated_early_pipeline)
				st.terrain_generated_early_pipeline = nil
			}
			if st.terrain_generated_early_fragment != nil {
				vulkan_backend_destroy_shader_impl(st.terrain_generated_early_fragment)
				st.terrain_generated_early_fragment = nil
			}
			if st.terrain_generated_depth_pipeline != nil {
				terrain_retire_pipeline(st.terrain_generated_depth_pipeline)
				st.terrain_generated_depth_pipeline = nil
			}
			if st.terrain_generated_depth_fragment != nil {
				vulkan_backend_destroy_shader_impl(st.terrain_generated_depth_fragment)
				st.terrain_generated_depth_fragment = nil
			}
			if st.terrain_generated_shadow_pipeline != nil {
				terrain_retire_pipeline(st.terrain_generated_shadow_pipeline)
				st.terrain_generated_shadow_pipeline = nil
			}
			st.terrain_generated = false
			log.info("[BF_GPU/Vulkan] terrain: prototype material restored")
		}
		return
	}
	if !TERRAIN_GENERATED.result_ready do return
	if TERRAIN_GENERATED.result_generation != TERRAIN_GENERATED.generation {
		// A newer source was published while this result was compiling.
		terrain_generated_result_free_locked(&TERRAIN_GENERATED)
		return
	}

	frag_spirv := TERRAIN_GENERATED.result_frag_spirv
	frag_path := TERRAIN_GENERATED.result_frag_path
	frag_ok := TERRAIN_GENERATED.result_frag_ok
	early_spirv := TERRAIN_GENERATED.result_early_spirv
	early_path := TERRAIN_GENERATED.result_early_path
	early_ok := TERRAIN_GENERATED.result_early_ok
	depth_spirv := TERRAIN_GENERATED.result_depth_spirv
	depth_path := TERRAIN_GENERATED.result_depth_path
	depth_ok := TERRAIN_GENERATED.result_depth_ok
	depth_normals := TERRAIN_GENERATED.result_depth_normals
	TERRAIN_GENERATED.result_frag_spirv = nil
	TERRAIN_GENERATED.result_early_spirv = nil
	TERRAIN_GENERATED.result_depth_spirv = nil
	TERRAIN_GENERATED.result_frag_path = ""
	TERRAIN_GENERATED.result_early_path = ""
	TERRAIN_GENERATED.result_depth_path = ""
	TERRAIN_GENERATED.result_ready = false
	TERRAIN_GENERATED.result_frag_ok = false
	TERRAIN_GENERATED.result_early_ok = false
	TERRAIN_GENERATED.result_depth_ok = false
	TERRAIN_GENERATED.result_depth_normals = false
	TERRAIN_GENERATED.pending = false

	if frag_ok {
		_ = terrain_build_generated_from_spirv(
			frag_spirv, frag_path,
			early_ok ? early_spirv : nil, early_ok ? early_path : "",
			depth_ok ? depth_spirv : nil, depth_ok ? depth_path : "",
			depth_normals,
		)
	} else {
		log.warn("[BF_GPU/Vulkan] terrain: generated material compile failed; keeping the current surface")
	}
	if frag_spirv != nil do delete(frag_spirv, runtime.heap_allocator())
	if early_spirv != nil do delete(early_spirv, runtime.heap_allocator())
	if depth_spirv != nil do delete(depth_spirv, runtime.heap_allocator())
	if frag_path != "" do delete(frag_path, runtime.heap_allocator())
	if early_path != "" do delete(early_path, runtime.heap_allocator())
	if depth_path != "" do delete(depth_path, runtime.heap_allocator())
}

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

	// Solid editor mesh (terrain legacy overlay): Line shaders, triangle topology
	// and depth.
	mesh_pipeline:           rawptr,
	// Textured preview meshes (depth tested) and the overlay layer drawn without
	// depth testing so socket previews stay visible through geometry.
	preview_depth_pipeline:  rawptr,
	preview_pipeline:        rawptr,
	mesh_buffers:            [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	mesh_mapped:             [MAX_FRAMES_IN_FLIGHT]rawptr,
	// Indexed terrain: one shared LOD index buffer, one indirect args buffer, and
	// the GPU surface data (height field, per-node constants, root header) per
	// frame slot. Positions are generated in the vertex shader; there is no CPU
	// vertex buffer.
	terrain_index_buffers:   [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	terrain_index_mapped:    [MAX_FRAMES_IN_FLIGHT]rawptr,
	terrain_args_buffers:    [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	terrain_args_mapped:     [MAX_FRAMES_IN_FLIGHT]rawptr,
	terrain_height_buffers:  [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	terrain_height_mapped:   [MAX_FRAMES_IN_FLIGHT]rawptr,
	terrain_node_buffers:    [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	terrain_node_mapped:     [MAX_FRAMES_IN_FLIGHT]rawptr,
	terrain_root_buffers:    [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	terrain_root_mapped:     [MAX_FRAMES_IN_FLIGHT]rawptr,
	// Micro-decal normal-depth layers: one RGBA8 storage buffer per slot and
	// terrain instance, plus the small textured-decal lists. Uploaded only when
	// the layer/list revision moves.
	terrain_decal_buffers:           [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	terrain_decal_mapped:            [MAX_FRAMES_IN_FLIGHT]rawptr,
	terrain_decal_list_buffers:      [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	terrain_decal_list_mapped:       [MAX_FRAMES_IN_FLIGHT]rawptr,
	terrain_slot_decal_revision:     [MAX_FRAMES_IN_FLIGHT][TERRAIN_MAX_INSTANCES]u64,
	terrain_slot_decal_list_revision: [MAX_FRAMES_IN_FLIGHT][TERRAIN_MAX_INSTANCES]u64,
	// Hash of the static terrain root header written for each slot/instance,
	// and the last frame that wrote the per-frame lighting/shadow fields.
	terrain_slot_root_hash:          [MAX_FRAMES_IN_FLIGHT][TERRAIN_MAX_INSTANCES]u64,
	terrain_slot_frame_stamp:        [MAX_FRAMES_IN_FLIGHT]u64,
	// Terrain splat layer. One greyscale storage buffer per slot, uploaded when
	// the editor's layer-id map revision moves.
	terrain_splat_buffers:       [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	terrain_splat_mapped:        [MAX_FRAMES_IN_FLIGHT]rawptr,
	terrain_slot_splat_revision: [MAX_FRAMES_IN_FLIGHT]u64,
	// Terrain-as-occludee: per-candidate AABBs (host-visible) and the compacted
	// args + GPU draw count the indirect-count draw consumes.
	terrain_bounds_buffers:       [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	terrain_bounds_mapped:        [MAX_FRAMES_IN_FLIGHT]rawptr,
	// Debug-only readback of the terrain cull candidates (coord + Hi-Z survivor
	// flag) so the CullingBounds overlay can color chunks the Hi-Z pass rejected.
	terrain_cull_debug_buffers:   [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	terrain_cull_debug_mapped:    [MAX_FRAMES_IN_FLIGHT]rawptr,
	terrain_compact_args_buffers: [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	terrain_count_buffers:        [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	// GPU terrain cull inputs/outputs: per-level clipmap descriptors (shared, the
	// leaves are the same for both passes) and the shade cull's outputs. The cull
	// itself is TerrainCull.comp. The depth prepass has its own output set below so
	// an earlier prepass draw never aliases a later shade-cull write.
	terrain_chunk_buffers:            [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	terrain_chunk_mapped:             [MAX_FRAMES_IN_FLIGHT]rawptr,
	terrain_candidate_count_buffers:  [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	// GPU-driven build (TerrainBuild.comp). The build writes the leaf count per instance
	// and rebuilds the chunk descriptors into terrain_chunk_buffers each frame.
	terrain_build_count_buffers:      [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	terrain_slot_build_done:          [MAX_FRAMES_IN_FLIGHT][TERRAIN_MAX_INSTANCES]bool,
	// Prepass cull outputs. The depth-prepass cull writes these and the prepass
	// draw reads them, so the shade cull (recorded later on the same graphics
	// command buffer) can overwrite its own set without a write-after-read hazard.
	terrain_prepass_args_buffers:            [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	terrain_prepass_node_buffers:            [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	terrain_prepass_bounds_buffers:          [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	terrain_prepass_candidate_count_buffers: [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	// The vertex shader reaches the node array through the per-instance root header,
	// so the prepass needs its own root pointing at terrain_prepass_node_buffers.
	terrain_prepass_root_buffers: [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	terrain_prepass_root_mapped:  [MAX_FRAMES_IN_FLIGHT]rawptr,
	// Per frame-slot clipmap cache. index_signature gates the one-time shared
	// topology upload; clip_generation gates each instance's block and chunk flush
	// so an unchanged clipmap is not re-uploaded each frame.
	terrain_slot_index_signature:  [MAX_FRAMES_IN_FLIGHT]u64,
	terrain_slot_clip_generation:  [MAX_FRAMES_IN_FLIGHT][TERRAIN_MAX_INSTANCES]u64,
	terrain_slot_level_generation: [MAX_FRAMES_IN_FLIGHT][TERRAIN_MAX_INSTANCES][TERRAIN_CLIP_LEVELS]u64,
	terrain_slot_chunk_count:      [MAX_FRAMES_IN_FLIGHT][TERRAIN_MAX_INSTANCES]u32,
	terrain_slot_draw_count: [MAX_FRAMES_IN_FLIGHT][TERRAIN_MAX_INSTANCES]u32,
	terrain_slot_hzb_compacted: [MAX_FRAMES_IN_FLIGHT][TERRAIN_MAX_INSTANCES]bool,
	terrain_slot_upload_ok: [MAX_FRAMES_IN_FLIGHT][TERRAIN_MAX_INSTANCES]bool,
	// The GPU cull runs once per frame (the first culling pass); later passes only
	// compact.
	terrain_slot_cull_built: [MAX_FRAMES_IN_FLIGHT][TERRAIN_MAX_INSTANCES]bool,
	// Generic preview meshes for overlay mesh layers 1..7, plus the shared
	// preview texture texel buffer per frame slot.
	preview_buffers:           [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	preview_mapped:            [MAX_FRAMES_IN_FLIGHT]rawptr,
	preview_texture_buffers:   [MAX_FRAMES_IN_FLIGHT]Vulkan_Buffer,
	preview_texture_mapped:    [MAX_FRAMES_IN_FLIGHT]rawptr,
	preview_texture_epoch:     [MAX_FRAMES_IN_FLIGHT]u64,
	terrain_pipeline:        rawptr,
	// Depth-write-off early-fragment-test sibling used when the Hi-Z prepass
	// already wrote this frame's terrain depth.
	terrain_early_pipeline:        rawptr,
	terrain_early_fragment_shader: rawptr,
	terrain_wireframe_pipeline: rawptr,
	// Depth-only sibling of terrain_pipeline, used by the Hi-Z depth prepass so
	// the heightfield feeds the current-frame occlusion pyramid.
	terrain_depth_pipeline: rawptr,
	terrain_depth_shader:   rawptr,
	// Depth-only sibling for the shadow cascades (D24S8 target, dynamic bias).
	terrain_shadow_pipeline: rawptr,
	// Terrain replay into the additive overdraw target (Terrain.vert + a step
	// fragment), so the heightfield contributes to the Overdraw view.
	terrain_overdraw_pipeline: rawptr,
	terrain_overdraw_depth_pipeline: rawptr,
	terrain_overdraw_shader:   rawptr,
	terrain_vertex_shader:   rawptr,
	// Depth-only shadow sibling of terrain_vertex_shader: keeps morph/weld
	// position, skips normals/UV/LOD outputs the lit pass alone consumes.
	terrain_shadow_vertex_shader: rawptr,
	terrain_fragment_shader: rawptr,
	// Generated graph material, kept apart from the prototype so clearing the
	// material can switch back without recompiling the prototype shader.
	terrain_generated_pipeline: rawptr,
	terrain_generated_early_pipeline: rawptr,
	terrain_generated_early_fragment: rawptr,
	terrain_generated_fragment: rawptr,
	terrain_generated_depth_pipeline: rawptr,
	terrain_generated_depth_fragment: rawptr,
	terrain_generated_shadow_pipeline: rawptr,
	// Superseded generated pipelines awaiting graphics-timeline completion.
	terrain_retired_pipelines: [TERRAIN_RETIRED_MAX]rawptr,
	terrain_retired_tags:      [TERRAIN_RETIRED_MAX]u64,
	terrain_retired_count:     int,
	// True when terrain_pipeline is the generated graph material, whose
	// pipeline layout includes the bindless set (set 1).
	terrain_generated:       bool,

	pipeline:        rawptr,
	vertex_shader:   rawptr,
	fragment_shader: rawptr,
	preview_vertex_shader:   rawptr,
	preview_fragment_shader: rawptr,

	initialized: bool,
}

@(private)
DEBUG_STATE: Debug_GPU_State

// Editor overlay lines

// Per-layer host storage for gizmo lines, kept independent of the mapped line
// buffer capacity so a wider CullingBounds box budget does not multiply these
// arrays.
OVERLAY_LINE_CAP :: 16384

@(private)
Overlay_Lines_State :: struct {
	lock:  sync.Mutex,
	verts: [OVERLAY_LINE_CAP]Debug_Line_Vertex,
	count: int,
}

@(private)
OVERLAY_LINES: Overlay_Lines_State

// Editor tools share the viewport through line layers. Layer 0 is the level
// tool's original single set; extra layers let splines, PCG and foliage publish
// previews without overwriting it.
OVERLAY_LINE_LAYER_COUNT :: 8
OVERLAY_LINE_EXTRA_COUNT :: OVERLAY_LINE_LAYER_COUNT - 1

@(private)
OVERLAY_LAYER_LINES: [OVERLAY_LINE_EXTRA_COUNT]Overlay_Lines_State

@(private)
overlay_layer_lines_state :: proc(layer: u32) -> ^Overlay_Lines_State {
	if layer == 0 do return &OVERLAY_LINES
	if layer >= OVERLAY_LINE_LAYER_COUNT do return nil
	return &OVERLAY_LAYER_LINES[layer - 1]
}

@(private)
overlay_layer_lines_write :: proc(
	state: ^Overlay_Lines_State,
	vertices: [^]Core.Overlay_Line_Vertex,
	count: u32,
) -> bool {
	if state == nil do return false
	if count > 0 && vertices == nil do return false
	n := min(int(count), OVERLAY_LINE_CAP)
	sync.mutex_lock(&state.lock)
	state.count = n
	for i in 0 ..< n {
		v := vertices[i]
		state.verts[i] = Debug_Line_Vertex {
			position = {v.position[0], v.position[1], v.position[2], 1.0},
			color    = v.color,
		}
	}
	sync.mutex_unlock(&state.lock)
	return true
}

// overlay_layer_lines_set replaces one layer. Safe to call from a tool system on
// any worker; the recording thread copies under the layer lock.
overlay_layer_lines_set :: proc(
	layer: u32,
	vertices: [^]Core.Overlay_Line_Vertex,
	count: u32,
) -> bool {
	return overlay_layer_lines_write(overlay_layer_lines_state(layer), vertices, count)
}

overlay_layer_lines_clear :: proc(layer: u32) {
	state := overlay_layer_lines_state(layer)
	if state == nil do return
	sync.mutex_lock(&state.lock)
	state.count = 0
	sync.mutex_unlock(&state.lock)
}

// overlay_lines_set replaces layer 0, the level tool's original set.
overlay_lines_set :: proc(vertices: [^]Core.Overlay_Line_Vertex, count: u32) -> bool {
	return overlay_layer_lines_set(0, vertices, count)
}

overlay_lines_clear :: proc() {
	overlay_layer_lines_clear(0)
}

@(private)
overlay_layer_lines_count :: proc(state: ^Overlay_Lines_State) -> int {
	sync.mutex_lock(&state.lock)
	n := state.count
	sync.mutex_unlock(&state.lock)
	return n
}

@(private)
overlay_lines_count :: proc() -> int {
	total := overlay_layer_lines_count(&OVERLAY_LINES)
	for &state in OVERLAY_LAYER_LINES do total += overlay_layer_lines_count(&state)
	return total
}

@(private)
overlay_layer_lines_copy :: proc(
	state: ^Overlay_Lines_State,
	dst: [^]Debug_Line_Vertex,
	count: ^int,
	capacity: int,
) {
	sync.mutex_lock(&state.lock)
	for i in 0 ..< state.count {
		if count^ >= capacity do break
		dst[count^] = state.verts[i]
		count^ += 1
	}
	sync.mutex_unlock(&state.lock)
}

// Editor overlay mesh: a world-space triangle list (the terrain surface).
// Same vertex layout as the lines; the recording thread copies it into the
// solid buffer and draws it depth-tested inside the HDR scope.
@(private)
Overlay_Mesh_State :: struct {
	lock:  sync.Mutex,
	verts: [TERRAIN_MESH_MAX_VERTICES]Debug_Line_Vertex,
	count: int,
}

@(private)
OVERLAY_MESH: Overlay_Mesh_State

// Editor tools share the viewport through mesh layers, mirroring the line
// layers. Layer 0 is the terrain surface (its own material); layers 1..7 are
// generic vertex-colour previews drawn with the solid debug pipeline. Layer 4
// is drawn without depth testing so socket preview meshes stay visible through
// enclosing geometry.
OVERLAY_MESH_LAYER_COUNT :: 8
OVERLAY_MESH_EXTRA_COUNT :: OVERLAY_MESH_LAYER_COUNT - 1
OVERLAY_MESH_OVERLAY_LAYER :: u32(4)

@(private)
Preview_Mesh_State :: struct {
	lock:  sync.Mutex,
	verts: [PREVIEW_MESH_MAX_VERTICES]Core.Overlay_Preview_Vertex,
	count: int,
}

@(private)
OVERLAY_LAYER_MESH: [OVERLAY_MESH_EXTRA_COUNT]Preview_Mesh_State

@(private)
Preview_Texture_State :: struct {
	lock:  sync.Mutex,
	texels: [PREVIEW_TEXTURE_TEXELS]u32,
	count: u32,
	epoch: u64,
}

@(private)
OVERLAY_PREVIEW_TEXTURES: Preview_Texture_State

@(private)
overlay_mesh_write :: proc(state: ^Overlay_Mesh_State, vertices: [^]Core.Overlay_Line_Vertex, count: u32) -> bool {
	if count > 0 && vertices == nil do return false
	n := min(int(count), len(state.verts))
	sync.mutex_lock(&state.lock)
	state.count = n
	for i in 0 ..< n {
		v := vertices[i]
		state.verts[i] = Debug_Line_Vertex {
			position = {v.position[0], v.position[1], v.position[2], 1.0},
			color    = v.color,
		}
	}
	sync.mutex_unlock(&state.lock)
	return true
}

@(private)
overlay_layer_mesh_state :: proc(layer: u32) -> ^Preview_Mesh_State {
	if layer == 0 || layer >= OVERLAY_MESH_LAYER_COUNT do return nil
	return &OVERLAY_LAYER_MESH[layer - 1]
}

overlay_mesh_set :: proc(vertices: [^]Core.Overlay_Line_Vertex, count: u32) -> bool {
	return overlay_mesh_write(&OVERLAY_MESH, vertices, count)
}

overlay_mesh_clear :: proc() {
	sync.mutex_lock(&OVERLAY_MESH.lock)
	OVERLAY_MESH.count = 0
	sync.mutex_unlock(&OVERLAY_MESH.lock)
}

// overlay_layer_mesh_set replaces one mesh layer. Layer 0 is the terrain
// surface; 1..7 are previews. A zero count clears the layer. Untextured
// vertices use texture index 0 (the preview shader samples white).
overlay_layer_mesh_set :: proc(
	layer: u32,
	vertices: [^]Core.Overlay_Line_Vertex,
	count: u32,
) -> bool {
	if layer == 0 do return overlay_mesh_set(vertices, count)
	state := overlay_layer_mesh_state(layer)
	if state == nil do return false
	if count > 0 && vertices == nil do return false
	n := min(int(count), len(state.verts))
	sync.mutex_lock(&state.lock)
	state.count = n
	for i in 0 ..< n {
		v := vertices[i]
		state.verts[i] = Core.Overlay_Preview_Vertex {
			position = v.position,
			color    = v.color,
		}
	}
	sync.mutex_unlock(&state.lock)
	return true
}

// overlay_layer_preview_mesh_set replaces one preview layer with the textured
// preview vertex layout. Layer 0 is the terrain surface and is rejected.
overlay_layer_preview_mesh_set :: proc(
	layer: u32,
	vertices: [^]Core.Overlay_Preview_Vertex,
	count: u32,
) -> bool {
	state := overlay_layer_mesh_state(layer)
	if state == nil do return false
	if count > 0 && vertices == nil do return false
	n := min(int(count), len(state.verts))
	sync.mutex_lock(&state.lock)
	state.count = n
	for i in 0 ..< n do state.verts[i] = vertices[i]
	sync.mutex_unlock(&state.lock)
	return true
}

// overlay_preview_textures_set replaces the shared preview texture list. Each
// texture is resampled into the fixed PREVIEW_TEXTURE_SIZE square slot.
overlay_preview_textures_set :: proc(
	textures: [^]Core.Overlay_Preview_Texture,
	count: u32,
) -> bool {
	if count > 0 && textures == nil do return false
	state := &OVERLAY_PREVIEW_TEXTURES
	n := min(int(count), PREVIEW_TEXTURE_MAX_COUNT)
	sync.mutex_lock(&state.lock)
	state.count = u32(n)
	for index in 0 ..< n {
		tex := textures[index]
		slot := index * PREVIEW_TEXTURE_SIZE * PREVIEW_TEXTURE_SIZE
		if tex.pixels == nil || tex.width == 0 || tex.height == 0 {
			for i in 0 ..< PREVIEW_TEXTURE_SIZE * PREVIEW_TEXTURE_SIZE {
				state.texels[slot + i] = 0xFFFF_FFFF
			}
			continue
		}
		width := int(tex.width)
		height := int(tex.height)
		for y in 0 ..< PREVIEW_TEXTURE_SIZE {
			fy := (f32(y) + 0.5) / f32(PREVIEW_TEXTURE_SIZE) * f32(height) - 0.5
			y0 := int(math.floor_f32(fy))
			t := fy - f32(y0)
			y0 = clamp(y0, 0, height - 1)
			y1 := clamp(y0 + 1, 0, height - 1)
			for x in 0 ..< PREVIEW_TEXTURE_SIZE {
				fx := (f32(x) + 0.5) / f32(PREVIEW_TEXTURE_SIZE) * f32(width) - 0.5
				x0 := int(math.floor_f32(fx))
				s := fx - f32(x0)
				x0 = clamp(x0, 0, width - 1)
				x1 := clamp(x0 + 1, 0, width - 1)
				at00 := (y0 * width + x0) * 4
				at10 := (y0 * width + x1) * 4
				at01 := (y1 * width + x0) * 4
				at11 := (y1 * width + x1) * 4
				packed: u32
				for channel in 0 ..< 4 {
					a := f32(tex.pixels[at00 + channel]) * (1 - s) + f32(tex.pixels[at10 + channel]) * s
					b := f32(tex.pixels[at01 + channel]) * (1 - s) + f32(tex.pixels[at11 + channel]) * s
					value := u32(clamp(a * (1 - t) + b * t, 0, 255) + 0.5)
					packed |= value << u32(channel * 8)
				}
				state.texels[slot + y * PREVIEW_TEXTURE_SIZE + x] = packed
			}
		}
	}
	state.epoch += 1
	sync.mutex_unlock(&state.lock)
	return true
}

overlay_layer_preview_mesh_clear :: proc(layer: u32) {
	overlay_layer_mesh_clear(layer)
}

overlay_layer_mesh_clear :: proc(layer: u32) {
	if layer == 0 {
		overlay_mesh_clear()
		return
	}
	state := overlay_layer_mesh_state(layer)
	if state == nil do return
	sync.mutex_lock(&state.lock)
	state.count = 0
	sync.mutex_unlock(&state.lock)
}

@(private)
overlay_preview_mesh_count :: proc() -> int {
	total := 0
	for &state in OVERLAY_LAYER_MESH {
		sync.mutex_lock(&state.lock)
		total += state.count
		sync.mutex_unlock(&state.lock)
	}
	return total
}

// overlay_preview_mesh_copy_except concatenates every preview layer but
// `exclude_layer` into `dst`. The caller owns dst and checks the count.
@(private)
overlay_preview_mesh_copy_except :: proc(dst: [^]Core.Overlay_Preview_Vertex, exclude_layer: u32) -> int {
	count := 0
	for &state, i in OVERLAY_LAYER_MESH {
		if u32(i + 1) == exclude_layer do continue
		sync.mutex_lock(&state.lock)
		for i in 0 ..< state.count {
			if count >= PREVIEW_MESH_MAX_VERTICES do break
			dst[count] = state.verts[i]
			count += 1
		}
		sync.mutex_unlock(&state.lock)
		if count >= PREVIEW_MESH_MAX_VERTICES do break
	}
	return count
}

@(private)
overlay_preview_mesh_copy_layer_into :: proc(
	dst: [^]Core.Overlay_Preview_Vertex,
	start: int,
	layer: u32,
) -> int {
	state := overlay_layer_mesh_state(layer)
	if state == nil || start < 0 || start >= PREVIEW_MESH_MAX_VERTICES do return 0
	sync.mutex_lock(&state.lock)
	n := min(state.count, PREVIEW_MESH_MAX_VERTICES - start)
	for i in 0 ..< n do dst[start + i] = state.verts[i]
	sync.mutex_unlock(&state.lock)
	return n
}

@(private)
overlay_mesh_count :: proc() -> int {
	sync.mutex_lock(&OVERLAY_MESH.lock)
	n := OVERLAY_MESH.count
	sync.mutex_unlock(&OVERLAY_MESH.lock)
	return n
}

// terrain_overlay_active reports whether the editor is drawing the authored
// terrain surface into this frame. The surface writes the shared depth buffer
// that the Hi-Z pyramid is rebuilt from, so while it is present the renderer
// skips depth occlusion (the terrain is not ready to act as an occluder).
terrain_overlay_active :: proc() -> bool {
	if terrain_mesh_active() do return true
	return overlay_mesh_count() >= 3
}

// Scene clip: the sub-rect of the window (normalized 0..1, top-left origin)
// that the 3D editor overlays may draw into. The editor sets it to the viewport
// cell so world-space wireframes and the terrain do not bleed over the docked
// panels, whatever the panel opacity. A zero size means the whole window.
@(private)
Scene_Clip_State :: struct {
	lock:    sync.Mutex,
	rect:    [4]f32,
	// visible is false while another tab or tool covers the viewport cell.
	visible: bool,
}

@(private)
SCENE_CLIP: Scene_Clip_State = {visible = true}

set_scene_visible :: proc(visible: bool) {
	sync.mutex_lock(&SCENE_CLIP.lock)
	SCENE_CLIP.visible = visible
	sync.mutex_unlock(&SCENE_CLIP.lock)
}

scene_visible :: proc() -> bool {
	sync.mutex_lock(&SCENE_CLIP.lock)
	visible := SCENE_CLIP.visible
	sync.mutex_unlock(&SCENE_CLIP.lock)
	return visible
}

// scene_clip_write updates the clip rect without touching the host viewport
// size; pane recording uses it between panes.
@(private)
scene_clip_write :: proc(rect: [4]f32) {
	r := rect
	if !(r[2] > 0) || !(r[3] > 0) do r = {0, 0, 1, 1}
	sync.mutex_lock(&SCENE_CLIP.lock)
	SCENE_CLIP.rect = r
	sync.mutex_unlock(&SCENE_CLIP.lock)
}

set_scene_clip :: proc(rect: [4]f32) {
	r := rect
	if !(r[2] > 0) || !(r[3] > 0) do r = {0, 0, 1, 1}
	scene_clip_write(r)

	// The 3D pass renders at the clip resolution so the camera aspect and the
	// post chain targets match the viewport cell instead of the whole window.
	if extent := BF_GPU_STATE.vulkan.swapchain.extent; extent.width > 0 && extent.height > 0 {
		clip := scene_clip_rect(extent)
		if clip.extent.width > 0 && clip.extent.height > 0 {
			renderer_set_viewport(f32(clip.extent.width), f32(clip.extent.height))
		}
	}
}

@(private)
scene_clip_rect :: proc(extent: vk.Extent2D) -> vk.Rect2D {
	sync.mutex_lock(&SCENE_CLIP.lock)
	r := SCENE_CLIP.rect
	sync.mutex_unlock(&SCENE_CLIP.lock)
	if extent.width == 0 || extent.height == 0 do return {offset = {0, 0}, extent = extent}

	//* Floor the start and ceil the end. Truncating both leaves the last
	//* physical row/column of the cell uncovered, which shows as a black seam
	//* that jitters as the dock sizes change.
	x0 := clamp(int(math.floor_f32(r[0] * f32(extent.width))), 0, int(extent.width))
	y0 := clamp(int(math.floor_f32(r[1] * f32(extent.height))), 0, int(extent.height))
	x1 := clamp(int(math.ceil_f32((r[0] + r[2]) * f32(extent.width))), 0, int(extent.width))
	y1 := clamp(int(math.ceil_f32((r[1] + r[3]) * f32(extent.height))), 0, int(extent.height))
	if x1 <= x0 || y1 <= y0 do return {offset = {0, 0}, extent = extent}
	return {
		offset = {i32(x0), i32(y0)},
		extent = {u32(x1 - x0), u32(y1 - y0)},
	}
}

// Graphics pipeline descriptions whose sample count follows the geometry
// target. Shared by init and the in-place AA-switch rebuild.
@(private)
debug_line_pipeline_desc :: proc(
	vert, frag: rawptr,
	formats: []vk.Format,
) -> Graphics_Pipeline_Description {
	return {
		name                   = "BF_GPU.Debug.Lines",
		vertex_shader          = vert,
		fragment_shader        = frag,
		push_constant_size     = u32(size_of(u64)), // scratch param pointer
		descriptor_set_layouts = nil,
		color_formats          = formats,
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
}

@(private)
terrain_surface_pipeline_desc :: proc(
	tvert, tfrag: rawptr,
	formats: []vk.Format,
) -> Graphics_Pipeline_Description {
	return {
		name                   = "BF_GPU.Terrain",
		vertex_shader          = tvert,
		fragment_shader        = tfrag,
		push_constant_size     = u32(size_of(PC_Terrain)),
		descriptor_set_layouts = vulkan_descriptor_pipeline_layouts(),
		color_formats          = formats,
		depth_format           = VULKAN_TRADITIONAL_STATE.depth_format,
		depth_test             = true,
		depth_write            = true,
		// Equal depth must pass: the depth prepass already wrote this surface's
		// depth with the same bias, so strict LESS would reject the whole
		// terrain and leave a black silhouette. Positive bias still pushes the
		// surface behind scene geometry that rests on it.
		depth_compare          = .LESS_OR_EQUAL,
		depth_bias_constant    = 1.0,
		depth_bias_slope       = 1.0,
		cull_mode              = {},
		front_face             = .CLOCKWISE,
		samples                = vulkan_traditional_msaa_samples(),
		blend_enable           = false,
		line_list              = false,
		// Use the shared bindless layout for textured decals.
		uses_classic_sets      = false,
	}
}

@(private)
terrain_generated_pipeline_desc :: proc(
	tvert, tfrag: rawptr,
	formats: []vk.Format,
) -> Graphics_Pipeline_Description {
	return {
		name                   = "BF_GPU.Terrain.Generated",
		vertex_shader          = tvert,
		fragment_shader        = tfrag,
		push_constant_size     = u32(size_of(PC_Terrain)),
		descriptor_set_layouts = vulkan_descriptor_pipeline_layouts(),
		color_formats          = formats,
		depth_format           = VULKAN_TRADITIONAL_STATE.depth_format,
		depth_test             = true,
		depth_write            = true,
		// Match the prototype surface: equal depth passes vs the prepared depth.
		depth_compare          = .LESS_OR_EQUAL,
		depth_bias_constant    = 1.0,
		depth_bias_slope       = 1.0,
		cull_mode              = {},
		front_face             = .CLOCKWISE,
		samples                = vulkan_traditional_msaa_samples(),
		blend_enable           = false,
		line_list              = false,
		// Use the renderer's active descriptor backend (sets or buffers). The draw
		// binds through vulkan_descriptor_bind_sets, which handles both.
		uses_classic_sets      = false,
	}
}

// Rebuilds only the pipelines whose create info bakes the geometry sample
// count. Terrain buffers, upload caches and the generated terrain shader stay
// alive, so a live AA switch does not lose terrain data or material.
vulkan_debug_rebuild_msaa_pipelines :: proc() {
	st := &DEBUG_STATE
	if !st.initialized || BF_GPU_STATE.vulkan.device == nil do return
	formats := [1]vk.Format{BF_GPU_STATE.vulkan.post_chain.hdr.format}

	if st.pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.pipeline)
		st.pipeline = nil
	}
	if st.mesh_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.mesh_pipeline)
		st.mesh_pipeline = nil
	}
	if st.vertex_shader != nil && st.fragment_shader != nil {
		desc := debug_line_pipeline_desc(st.vertex_shader, st.fragment_shader, formats[:])
		if p := vulkan_create_graphics_pipeline(&desc); p != nil {
			st.pipeline = p
		} else {
			log.warn("[BF_GPU/Vulkan] debug: line pipeline rebuild failed; chunk bounds disabled")
		}
		mesh_desc := desc
		mesh_desc.name          = "BF_GPU.Debug.Solid"
		mesh_desc.depth_test    = true
		mesh_desc.depth_write   = true
		mesh_desc.depth_compare = .LESS
		mesh_desc.line_list     = false
		if mesh := vulkan_create_graphics_pipeline(&mesh_desc); mesh != nil {
			st.mesh_pipeline = mesh
		} else {
			log.warn("[BF_GPU/Vulkan] debug: solid mesh pipeline rebuild failed")
		}
	}

	if st.preview_depth_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.preview_depth_pipeline)
		st.preview_depth_pipeline = nil
	}
	if st.preview_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.preview_pipeline)
		st.preview_pipeline = nil
	}
	if st.preview_vertex_shader != nil && st.preview_fragment_shader != nil {
		desc := debug_line_pipeline_desc(
			st.preview_vertex_shader, st.preview_fragment_shader, formats[:],
		)
		desc.name          = "BF_GPU.Debug.Preview"
		desc.depth_test    = true
		desc.depth_write   = true
		desc.depth_compare = .LESS
		desc.line_list     = false
		if depth_preview := vulkan_create_graphics_pipeline(&desc); depth_preview != nil {
			st.preview_depth_pipeline = depth_preview
			desc.name        = "BF_GPU.Debug.PreviewOverlay"
			desc.depth_test  = false
			desc.depth_write = false
			if preview := vulkan_create_graphics_pipeline(&desc); preview != nil {
				st.preview_pipeline = preview
			}
		} else {
			log.warn("[BF_GPU/Vulkan] debug: preview pipeline rebuild failed")
		}
	}

	if st.terrain_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.terrain_pipeline)
		st.terrain_pipeline = nil
	}
	if st.terrain_early_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.terrain_early_pipeline)
		st.terrain_early_pipeline = nil
	}
	if st.terrain_wireframe_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.terrain_wireframe_pipeline)
		st.terrain_wireframe_pipeline = nil
	}
	if st.terrain_vertex_shader != nil && st.terrain_fragment_shader != nil {
		tdesc := terrain_surface_pipeline_desc(
			st.terrain_vertex_shader, st.terrain_fragment_shader, formats[:],
		)
		if tp := vulkan_create_graphics_pipeline(&tdesc); tp != nil {
			st.terrain_pipeline = tp
		} else {
			log.warn("[BF_GPU/Vulkan] terrain: surface pipeline rebuild failed")
		}
		if st.terrain_early_fragment_shader != nil {
			ed := tdesc
			ed.name            = "BF_GPU.Terrain.NoDepth"
			ed.fragment_shader = st.terrain_early_fragment_shader
			ed.depth_write     = false
			if ep := vulkan_create_graphics_pipeline(&ed); ep != nil {
				st.terrain_early_pipeline = ep
			}
		}
		if BF_GPU_STATE.vulkan.fill_mode_non_solid_available {
			wire := tdesc
			wire.name         = "BF_GPU.Terrain.Wireframe"
			wire.polygon_mode = .LINE
			if wp := vulkan_create_graphics_pipeline(&wire); wp != nil {
				st.terrain_wireframe_pipeline = wp
			}
		}
	}

	if st.terrain_generated_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.terrain_generated_pipeline)
		st.terrain_generated_pipeline = nil
	}
	if st.terrain_generated_early_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.terrain_generated_early_pipeline)
		st.terrain_generated_early_pipeline = nil
	}
	if st.terrain_generated && st.terrain_vertex_shader != nil && st.terrain_generated_fragment != nil {
		desc := terrain_generated_pipeline_desc(
			st.terrain_vertex_shader, st.terrain_generated_fragment, formats[:],
		)
		if p := vulkan_create_graphics_pipeline(&desc); p != nil {
			st.terrain_generated_pipeline = p
		} else {
			log.warn("[BF_GPU/Vulkan] terrain: generated pipeline rebuild failed")
		}
		if st.terrain_generated_early_fragment != nil {
			ed := desc
			ed.name            = "BF_GPU.Terrain.Generated.NoDepth"
			ed.fragment_shader = st.terrain_generated_early_fragment
			ed.depth_write     = false
			if ep := vulkan_create_graphics_pipeline(&ed); ep != nil {
				st.terrain_generated_early_pipeline = ep
			}
		}
	}
}

// vulkan_debug_init builds the chunk-bounds line pipeline and one mapped
// vertex buffer per frame slot. Called after the traditional / post chain so
// the HDR format is known. Failure disables only the chunk-bounds view.
vulkan_debug_init :: proc() -> bool {
	st := &DEBUG_STATE
		if st.initialized do return true
		if BF_GPU_STATE.vulkan.device == nil do return false
		// Allow a fresh lazy line-buffer allocation after a re-init.
		DEBUG_LINES_ALLOC_FAILED = false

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

		formats := [1]vk.Format{BF_GPU_STATE.vulkan.post_chain.hdr.format}
		desc := debug_line_pipeline_desc(vert, frag, formats[:])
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

		// The solid mesh shares the line shaders; only topology and depth differ.
		mesh_desc := desc
		mesh_desc.name       = "BF_GPU.Debug.Solid"
		mesh_desc.depth_test = true
		mesh_desc.depth_write = true
		mesh_desc.depth_compare = .LESS
		mesh_desc.line_list  = false
		if mesh := vulkan_create_graphics_pipeline(&mesh_desc); mesh != nil {
			st.mesh_pipeline = mesh
		} else {
			log.warn("[BF_GPU/Vulkan] debug: solid mesh pipeline build failed; terrain surface disabled")
		}
		// Textured preview meshes use their own shaders (UV sampling from a texel
		// buffer) with depth-tested and no-depth variants.
		pvert := vulkan_backend_compile_shader_impl(
			strings.clone_to_cstring("Passes/Debug/PreviewMesh.vert", context.temp_allocator),
			strings.clone_to_cstring("vertex", context.temp_allocator),
		)
		pfrag := vulkan_backend_compile_shader_impl(
			strings.clone_to_cstring("Passes/Debug/PreviewMesh.frag", context.temp_allocator),
			strings.clone_to_cstring("fragment", context.temp_allocator),
		)
		if pvert != nil && pfrag != nil {
			preview_desc := debug_line_pipeline_desc(pvert, pfrag, formats[:])
			preview_desc.name             = "BF_GPU.Debug.Preview"
			preview_desc.depth_test       = true
			preview_desc.depth_write      = true
			preview_desc.depth_compare    = .LESS
			preview_desc.line_list        = false
			if depth_preview := vulkan_create_graphics_pipeline(&preview_desc); depth_preview != nil {
				st.preview_depth_pipeline = depth_preview
				st.preview_vertex_shader = pvert
				st.preview_fragment_shader = pfrag
				preview_desc.name        = "BF_GPU.Debug.PreviewOverlay"
				preview_desc.depth_test  = false
				preview_desc.depth_write = false
				if preview := vulkan_create_graphics_pipeline(&preview_desc); preview != nil {
					st.preview_pipeline = preview
				} else {
					log.warn("[BF_GPU/Vulkan] debug: overlay preview pipeline build failed")
				}
			} else {
				vulkan_backend_destroy_shader_impl(pvert)
				vulkan_backend_destroy_shader_impl(pfrag)
				log.warn("[BF_GPU/Vulkan] debug: depth preview pipeline build failed")
			}
		} else {
			if pvert != nil do vulkan_backend_destroy_shader_impl(pvert)
			if pfrag != nil do vulkan_backend_destroy_shader_impl(pfrag)
			log.warn("[BF_GPU/Vulkan] debug: preview mesh shaders failed; previews disabled")
		}

		// Dedicated terrain surface pipeline: a real material shader (prototype
		// base colour + world-aligned grid) rather than the debug line shaders.
		tvert := vulkan_backend_compile_shader_impl(
			strings.clone_to_cstring("Passes/Terrain/Terrain.vert", context.temp_allocator),
			strings.clone_to_cstring("vertex", context.temp_allocator),
		)
		tfrag := vulkan_backend_compile_shader_impl(
			strings.clone_to_cstring("Passes/Terrain/Terrain.frag", context.temp_allocator),
			strings.clone_to_cstring("fragment", context.temp_allocator),
		)
		if tvert != nil && tfrag != nil {
			tdesc := terrain_surface_pipeline_desc(tvert, tfrag, formats[:])
			shadow_vert := tvert
			shadow_vert_owned := false
			if terrain_shadow_fast_enabled() {
				if ts := vulkan_backend_compile_shader_impl(
					strings.clone_to_cstring("Passes/Terrain/TerrainShadow.vert", context.temp_allocator),
					strings.clone_to_cstring("vertex", context.temp_allocator),
				); ts != nil {
					shadow_vert = ts
					shadow_vert_owned = true
				} else {
					log.warn("[BF_GPU/Vulkan] terrain: shadow vertex shader failed; shadow pass keeps the surface vertex shader")
				}
			}
			if tp := vulkan_create_graphics_pipeline(&tdesc); tp != nil {
				st.terrain_pipeline = tp
				st.terrain_vertex_shader = tvert
				st.terrain_shadow_vertex_shader = shadow_vert_owned ? shadow_vert : nil
				st.terrain_fragment_shader = tfrag

				// No-depth sibling for the path that reuses Hi-Z prepass depth:
				// early fragment tests reject covered terrain before lighting, and
				// the shader's bounds/opacity discard cannot leave depth behind.
				if early_frag := vulkan_backend_compile_shader_impl(
					strings.clone_to_cstring("Passes/Terrain/TerrainEarly.frag", context.temp_allocator),
					strings.clone_to_cstring("fragment", context.temp_allocator),
				); early_frag != nil {
					ed := tdesc
					ed.name            = "BF_GPU.Terrain.NoDepth"
					ed.fragment_shader = early_frag
					ed.depth_write     = false
					if ep := vulkan_create_graphics_pipeline(&ed); ep != nil {
						st.terrain_early_pipeline = ep
						st.terrain_early_fragment_shader = early_frag
					} else {
						vulkan_backend_destroy_shader_impl(early_frag)
						log.warn("[BF_GPU/Vulkan] terrain: no-depth surface pipeline failed")
					}
				} else {
					log.warn("[BF_GPU/Vulkan] terrain: no-depth surface shader failed")
				}

				// Depth-only sibling for the Hi-Z prepass. Terrain.vert only needs
				// the vertex stream and viewProj, so an empty fragment suffices. It
				// always targets the single-sample Hi-Z depth attachment, including
				// when the main geometry pass is multisampled.
				if depth_frag := vulkan_backend_compile_shader_impl(
					strings.clone_to_cstring("Passes/Terrain/TerrainDepth.frag", context.temp_allocator),
					strings.clone_to_cstring("fragment", context.temp_allocator),
				); depth_frag != nil {
					dd := tdesc
					dd.name            = "BF_GPU.Terrain.DepthPrepass"
					dd.fragment_shader = depth_frag
					dd.color_formats   = nil
					dd.samples         = 1
					// The prepass writes the terrain depth the color pass later compares
					// equal against, so it keeps strict LESS against the cleared target.
					dd.depth_compare   = .LESS
					if dp := vulkan_create_graphics_pipeline(&dd); dp != nil {
						st.terrain_depth_pipeline = dp
						st.terrain_depth_shader = depth_frag
					} else {
						vulkan_backend_destroy_shader_impl(depth_frag)
						log.warn("[BF_GPU/Vulkan] terrain: depth prepass pipeline failed")
					}
					// Shadow-cascade sibling: same vertex/depth shaders, D24S8 target and
					// dynamic depth bias for the cascade texel slope scale.
					sd := tdesc
					sd.name            = "BF_GPU.Terrain.Shadow"
					sd.vertex_shader   = shadow_vert
					sd.fragment_shader = depth_frag
					sd.color_formats   = nil
					sd.depth_format    = .D24_UNORM_S8_UINT
					sd.samples         = 1
					sd.depth_compare   = .LESS
					sd.depth_bias_constant = 1.0
					sd.depth_bias_slope    = 1.0
					if sp := vulkan_create_graphics_pipeline(&sd); sp != nil {
						st.terrain_shadow_pipeline = sp
					} else {
						log.warn("[BF_GPU/Vulkan] terrain: shadow pipeline failed")
					}
				}

				// Wireframe terrain for the viewport Wireframe view.				// Wireframe terrain for the viewport Wireframe view. It shares the
				// prototype shaders and only flips the raster fill mode; it is absent
				// when the device lacks fillModeNonSolid and the view degrades to lit.
				if BF_GPU_STATE.vulkan.fill_mode_non_solid_available {
					wire := tdesc
					wire.name         = "BF_GPU.Terrain.Wireframe"
					wire.polygon_mode = .LINE
					if wp := vulkan_create_graphics_pipeline(&wire); wp != nil {
						st.terrain_wireframe_pipeline = wp
					} else {
						log.warn("[BF_GPU/Vulkan] terrain: wireframe pipeline failed")
					}
				}

				// Terrain replay into the additive overdraw target, so the heightfield
				// shows up in the Overdraw view. Optional: a failure only leaves the
				// terrain out of the accumulation.
				overdraw_format := BF_GPU_STATE.vulkan.post_chain.overdraw.format
				if overdraw_format != .UNDEFINED && BF_GPU_STATE.vulkan.post_chain.overdraw.image != {} {
					tofrag := vulkan_backend_compile_shader_impl(
						strings.clone_to_cstring("Passes/Terrain/TerrainOverdraw.frag", context.temp_allocator),
						strings.clone_to_cstring("fragment", context.temp_allocator),
					)
					if tofrag != nil {
						overdraw_formats := [1]vk.Format{overdraw_format}
						odesc := Graphics_Pipeline_Description {
							name                   = "BF_GPU.Terrain.Overdraw",
							vertex_shader          = tvert,
							fragment_shader        = tofrag,
							push_constant_size     = u32(size_of(PC_Terrain)),
							descriptor_set_layouts = nil,
							color_formats          = overdraw_formats[:],
							depth_format           = .UNDEFINED,
							depth_test             = false,
							depth_write            = false,
							cull_mode              = {},
							front_face             = .CLOCKWISE,
							samples                = 1,
							blend_enable           = true,
							blend_additive         = true,
							uses_classic_sets      = true,
						}
						if op := vulkan_create_graphics_pipeline(&odesc); op != nil {
							st.terrain_overdraw_pipeline = op
							st.terrain_overdraw_shader = tofrag
							// Depth-aware sibling for the Overdraw view when prepass depth is
							// available; matches the terrain surface test so hidden terrain
							// does not count as a shaded layer.
							ddesc := odesc
							ddesc.name = "BF_GPU.Terrain.OverdrawDepth"
							ddesc.depth_format = VULKAN_TRADITIONAL_STATE.depth_format
							ddesc.depth_test = true
							ddesc.depth_write = false
							ddesc.depth_compare = .LESS_OR_EQUAL
							ddesc.depth_bias_constant = 1.0
							ddesc.depth_bias_slope = 1.0
							if dp := vulkan_create_graphics_pipeline(&ddesc); dp != nil {
								st.terrain_overdraw_depth_pipeline = dp
							} else {
								log.warn("[BF_GPU/Vulkan] terrain: depth-aware overdraw pipeline failed")
							}
						} else {
							vulkan_backend_destroy_shader_impl(tofrag)
							log.warn("[BF_GPU/Vulkan] terrain: overdraw pipeline failed")
						}
					}
				}
			} else {
				log.warn("[BF_GPU/Vulkan] terrain: surface pipeline build failed; using debug solid")
				if shadow_vert_owned do vulkan_backend_destroy_shader_impl(shadow_vert)
				vulkan_backend_destroy_shader_impl(tfrag)
				vulkan_backend_destroy_shader_impl(tvert)
			}
		} else {
			if tvert != nil do vulkan_backend_destroy_shader_impl(tvert)
			if tfrag != nil do vulkan_backend_destroy_shader_impl(tfrag)
			log.warn("[BF_GPU/Vulkan] terrain: surface shader compile failed; using debug solid")
		}

		for slot in 0 ..< MAX_FRAMES_IN_FLIGHT {
			// The debug line buffer is allocated lazily on first use (see
			// debug_lines_ensure) so release game builds never reserve it.

			// The solid mesh buffer is optional: if it cannot be created the
			// wireframe still works and the terrain surface is simply skipped.
			mesh_buf, mesh_created := vulkan_create_buffer(
				TERRAIN_MESH_VERTEX_BYTES,
				{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
				.CPU_TO_GPU,
			)
			if mesh_created {
				mesh_mapped: rawptr
				if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, mesh_buf.allocation, &mesh_mapped) == .SUCCESS {
					st.mesh_buffers[slot] = mesh_buf
					st.mesh_mapped[slot] = mesh_mapped
				} else {
					vulkan_destroy_buffer_now(&mesh_buf)
				}
			}

			// Terrain mega mesh index + indirect args buffers. Optional: without
			// them the indexed terrain path is skipped and the old overlay mesh
			// path remains available.
			index_buf, index_created := vulkan_create_buffer(
				TERRAIN_INDEX_BYTES,
				{.INDEX_BUFFER},
				.CPU_TO_GPU,
			)
			if index_created {
				index_mapped: rawptr
				if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, index_buf.allocation, &index_mapped) == .SUCCESS {
					st.terrain_index_buffers[slot] = index_buf
					st.terrain_index_mapped[slot] = index_mapped
				} else {
					vulkan_destroy_buffer_now(&index_buf)
				}
			}
			args_buf, args_created := vulkan_create_buffer(
				TERRAIN_ARGS_TOTAL_BYTES,
				{.INDIRECT_BUFFER, .STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
				.CPU_TO_GPU,
			)
			if args_created {
				args_mapped: rawptr
				if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, args_buf.allocation, &args_mapped) == .SUCCESS {
					st.terrain_args_buffers[slot] = args_buf
					st.terrain_args_mapped[slot] = args_mapped
				} else {
					vulkan_destroy_buffer_now(&args_buf)
				}
			}

			// GPU surface data: the R32F-equivalent height field, the per-node
			// constants array and the root header the vertex shader reads through the
			// push constant's buffer reference.
			height_buf, height_created := vulkan_create_buffer(
				TERRAIN_HEIGHT_TOTAL_BYTES,
				{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
				.CPU_TO_GPU,
			)
			if height_created {
				height_mapped: rawptr
				if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, height_buf.allocation, &height_mapped) == .SUCCESS {
					st.terrain_height_buffers[slot] = height_buf
					st.terrain_height_mapped[slot] = height_mapped
				} else {
					vulkan_destroy_buffer_now(&height_buf)
				}
			}
			node_buf, node_created := vulkan_create_buffer(
				TERRAIN_NODE_TOTAL_BYTES,
				{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
				.CPU_TO_GPU,
			)
			if node_created {
				node_mapped: rawptr
				if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, node_buf.allocation, &node_mapped) == .SUCCESS {
					st.terrain_node_buffers[slot] = node_buf
					st.terrain_node_mapped[slot] = node_mapped
				} else {
					vulkan_destroy_buffer_now(&node_buf)
				}
			}
			root_buf, root_created := vulkan_create_buffer(
				TERRAIN_ROOT_TOTAL_BYTES,
				{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
				.CPU_TO_GPU,
			)
			if root_created {
				root_mapped: rawptr
				if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, root_buf.allocation, &root_mapped) == .SUCCESS {
					st.terrain_root_buffers[slot] = root_buf
					st.terrain_root_mapped[slot] = root_mapped
				} else {
					vulkan_destroy_buffer_now(&root_buf)
				}
			}

			// Micro-decal normal-depth layers: one storage buffer per slot covering
			// every terrain instance, plus the textured-decal lists, read by the
			// terrain fragment through the root header.
			decal_buf, decal_created := vulkan_create_buffer(
				TERRAIN_DECAL_TOTAL_BYTES,
				{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
				.CPU_TO_GPU,
			)
			if decal_created {
				decal_mapped: rawptr
				if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, decal_buf.allocation, &decal_mapped) == .SUCCESS {
					st.terrain_decal_buffers[slot] = decal_buf
					st.terrain_decal_mapped[slot] = decal_mapped
				} else {
					vulkan_destroy_buffer_now(&decal_buf)
				}
			}
			decal_list_buf, decal_list_created := vulkan_create_buffer(
				TERRAIN_DECAL_LIST_TOTAL_BYTES,
				{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
				.CPU_TO_GPU,
			)
			if decal_list_created {
				decal_list_mapped: rawptr
				if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, decal_list_buf.allocation, &decal_list_mapped) == .SUCCESS {
					st.terrain_decal_list_buffers[slot] = decal_list_buf
					st.terrain_decal_list_mapped[slot] = decal_list_mapped
				} else {
					vulkan_destroy_buffer_now(&decal_list_buf)
				}
			}

			// Terrain splat layer: greyscale layer ids, read through the root header.
			splat_buf, splat_created := vulkan_create_buffer(
				TERRAIN_SPLAT_BUFFER_BYTES,
				{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
				.CPU_TO_GPU,
			)
			if splat_created {
				splat_mapped: rawptr
				if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, splat_buf.allocation, &splat_mapped) == .SUCCESS {
					st.terrain_splat_buffers[slot] = splat_buf
					st.terrain_splat_mapped[slot] = splat_mapped
				} else {
					vulkan_destroy_buffer_now(&splat_buf)
				}
			}

			// Terrain-as-occludee buffers. Optional: without them the terrain keeps
			// the plain indirect draw path.
			bounds_buf, bounds_created := vulkan_create_buffer(
				TERRAIN_BOUNDS_TOTAL_BYTES,
				{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
				.CPU_TO_GPU,
			)
			if bounds_created {
				bounds_mapped: rawptr
				if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, bounds_buf.allocation, &bounds_mapped) == .SUCCESS {
					st.terrain_bounds_buffers[slot] = bounds_buf
					st.terrain_bounds_mapped[slot] = bounds_mapped
				} else {
					vulkan_destroy_buffer_now(&bounds_buf)
				}
			}
			// CullingBounds overlay readback: host-visible, written by the cull and
			// Hi-Z passes. Optional; the overlay simply omits occlusion state without it.
			cull_debug_buf, cull_debug_created := vulkan_create_buffer(
				TERRAIN_CULL_DEBUG_TOTAL_BYTES,
				{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS, .TRANSFER_SRC},
				.GPU_TO_CPU,
			)
			if cull_debug_created {
				cull_debug_mapped: rawptr
				if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, cull_debug_buf.allocation, &cull_debug_mapped) == .SUCCESS {
					// Zero so the count slot reads 0 before the first cull frame.
					mem.zero(cull_debug_mapped, int(TERRAIN_CULL_DEBUG_TOTAL_BYTES))
					st.terrain_cull_debug_buffers[slot] = cull_debug_buf
					st.terrain_cull_debug_mapped[slot] = cull_debug_mapped
				} else {
					vulkan_destroy_buffer_now(&cull_debug_buf)
				}
			}
			compact_buf, compact_created := vulkan_create_buffer(
				TERRAIN_ARGS_TOTAL_BYTES,
				{.INDIRECT_BUFFER, .STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
				.GPU_ONLY,
			)
			if compact_created {
				st.terrain_compact_args_buffers[slot] = compact_buf
			}
			count_buf, count_created := vulkan_create_buffer(
				TERRAIN_COUNT_TOTAL_BYTES,
				{.INDIRECT_BUFFER, .STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS, .TRANSFER_DST},
				.GPU_ONLY,
			)
			if count_created {
				st.terrain_count_buffers[slot] = count_buf
			}

			// GPU terrain cull data. The chunk descriptor buffer is host-visible (it is
			// re-uploaded on a terrain edit); the candidate count is GPU-resident
			// (written by TerrainCull.comp).
			chunk_buf, chunk_created := vulkan_create_buffer(
				TERRAIN_CHUNK_TOTAL_BYTES,
				{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
				.CPU_TO_GPU,
			)
			if chunk_created {
				chunk_mapped: rawptr
				if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, chunk_buf.allocation, &chunk_mapped) == .SUCCESS {
					st.terrain_chunk_buffers[slot] = chunk_buf
					st.terrain_chunk_mapped[slot] = chunk_mapped
				} else {
					vulkan_destroy_buffer_now(&chunk_buf)
				}
			}
			candidate_count_buf, candidate_count_created := vulkan_create_buffer(
				TERRAIN_COUNT_TOTAL_BYTES,
				{.INDIRECT_BUFFER, .STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
				.GPU_ONLY,
			)
			if candidate_count_created {
				st.terrain_candidate_count_buffers[slot] = candidate_count_buf
			}
			// GPU build output count (TerrainBuild.comp leaf count per instance).
			build_count_buf, build_count_created := vulkan_create_buffer(
				TERRAIN_COUNT_TOTAL_BYTES,
				{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS, .TRANSFER_DST},
				.GPU_ONLY,
			)
			if build_count_created {
				st.terrain_build_count_buffers[slot] = build_count_buf
			}

			// Prepass cull outputs: the depth-prepass cull writes these, keeping the
			// shade cull's buffers private. All GPU-resident except the root header,
			// which the host writes on each upload to point at the prepass node array.
			prepass_args_buf, prepass_args_created := vulkan_create_buffer(
				TERRAIN_ARGS_TOTAL_BYTES,
				{.INDIRECT_BUFFER, .STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
				.GPU_ONLY,
			)
			if prepass_args_created {
				st.terrain_prepass_args_buffers[slot] = prepass_args_buf
			}
			prepass_node_buf, prepass_node_created := vulkan_create_buffer(
				TERRAIN_NODE_TOTAL_BYTES,
				{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
				.GPU_ONLY,
			)
			if prepass_node_created {
				st.terrain_prepass_node_buffers[slot] = prepass_node_buf
			}
			prepass_bounds_buf, prepass_bounds_created := vulkan_create_buffer(
				TERRAIN_BOUNDS_TOTAL_BYTES,
				{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
				.GPU_ONLY,
			)
			if prepass_bounds_created {
				st.terrain_prepass_bounds_buffers[slot] = prepass_bounds_buf
			}
			prepass_candidate_count_buf, prepass_candidate_count_created := vulkan_create_buffer(
				TERRAIN_COUNT_TOTAL_BYTES,
				{.INDIRECT_BUFFER, .STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
				.GPU_ONLY,
			)
			if prepass_candidate_count_created {
				st.terrain_prepass_candidate_count_buffers[slot] = prepass_candidate_count_buf
			}
			prepass_root_buf, prepass_root_created := vulkan_create_buffer(
				TERRAIN_ROOT_TOTAL_BYTES,
				{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
				.CPU_TO_GPU,
			)
			if prepass_root_created {
				prepass_root_mapped: rawptr
				if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, prepass_root_buf.allocation, &prepass_root_mapped) == .SUCCESS {
					st.terrain_prepass_root_buffers[slot] = prepass_root_buf
					st.terrain_prepass_root_mapped[slot] = prepass_root_mapped
				} else {
					vulkan_destroy_buffer_now(&prepass_root_buf)
				}
			}

			// Preview-layer buffer: also optional, only the generic preview path
			// skips when it is unavailable.
			preview_buf, preview_created := vulkan_create_buffer(
				PREVIEW_MESH_VERTEX_BYTES,
				{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
				.CPU_TO_GPU,
			)
			if preview_created {
				preview_mapped: rawptr
				if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, preview_buf.allocation, &preview_mapped) == .SUCCESS {
					st.preview_buffers[slot] = preview_buf
					st.preview_mapped[slot] = preview_mapped
				} else {
					vulkan_destroy_buffer_now(&preview_buf)
				}
			}
			preview_tex_buf, preview_tex_created := vulkan_create_buffer(
				PREVIEW_TEXTURE_BYTES,
				{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
				.CPU_TO_GPU,
			)
			if preview_tex_created {
				preview_tex_mapped: rawptr
				if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, preview_tex_buf.allocation, &preview_tex_mapped) == .SUCCESS {
					st.preview_texture_buffers[slot] = preview_tex_buf
					st.preview_texture_mapped[slot] = preview_tex_mapped
				} else {
					vulkan_destroy_buffer_now(&preview_tex_buf)
				}
			}
		}

		st.initialized = true
		terrain_generated_async_init()
		log.info("[BF_GPU/Vulkan] overlay visualization ready (terrain, previews; lines are lazy)")
		return true
}

vulkan_debug_shutdown :: proc() {
	st := &DEBUG_STATE
	terrain_generated_async_shutdown()
	// vulkan_shutdown waits for the device before calling us, so every retired
	// pipeline can be released immediately.
	terrain_destroy_retired_pipelines_now()
	for slot in 0 ..< MAX_FRAMES_IN_FLIGHT {
		if st.buffers[slot].allocation != nil {
			if st.mapped[slot] != nil {
				vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, st.buffers[slot].allocation)
			}
			vulkan_destroy_buffer_now(&st.buffers[slot])
		}
		if st.mesh_buffers[slot].allocation != nil {
			if st.mesh_mapped[slot] != nil {
				vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, st.mesh_buffers[slot].allocation)
			}
			vulkan_destroy_buffer_now(&st.mesh_buffers[slot])
		}
		if st.terrain_height_buffers[slot].allocation != nil {
			if st.terrain_height_mapped[slot] != nil {
				vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, st.terrain_height_buffers[slot].allocation)
			}
			vulkan_destroy_buffer_now(&st.terrain_height_buffers[slot])
		}
		if st.terrain_node_buffers[slot].allocation != nil {
			if st.terrain_node_mapped[slot] != nil {
				vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, st.terrain_node_buffers[slot].allocation)
			}
			vulkan_destroy_buffer_now(&st.terrain_node_buffers[slot])
		}
		if st.terrain_root_buffers[slot].allocation != nil {
			if st.terrain_root_mapped[slot] != nil {
				vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, st.terrain_root_buffers[slot].allocation)
			}
			vulkan_destroy_buffer_now(&st.terrain_root_buffers[slot])
		}
		if st.terrain_decal_buffers[slot].allocation != nil {
			if st.terrain_decal_mapped[slot] != nil {
				vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, st.terrain_decal_buffers[slot].allocation)
			}
			vulkan_destroy_buffer_now(&st.terrain_decal_buffers[slot])
		}
		if st.terrain_decal_list_buffers[slot].allocation != nil {
			if st.terrain_decal_list_mapped[slot] != nil {
				vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, st.terrain_decal_list_buffers[slot].allocation)
			}
			vulkan_destroy_buffer_now(&st.terrain_decal_list_buffers[slot])
		}
		if st.terrain_splat_buffers[slot].allocation != nil {
			if st.terrain_splat_mapped[slot] != nil {
				vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, st.terrain_splat_buffers[slot].allocation)
			}
			vulkan_destroy_buffer_now(&st.terrain_splat_buffers[slot])
		}
		if st.preview_buffers[slot].allocation != nil {
			if st.preview_mapped[slot] != nil {
				vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, st.preview_buffers[slot].allocation)
			}
			vulkan_destroy_buffer_now(&st.preview_buffers[slot])
		}
		if st.preview_texture_buffers[slot].allocation != nil {
			if st.preview_texture_mapped[slot] != nil {
				vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, st.preview_texture_buffers[slot].allocation)
			}
			vulkan_destroy_buffer_now(&st.preview_texture_buffers[slot])
		}
		if st.terrain_index_buffers[slot].allocation != nil {
			if st.terrain_index_mapped[slot] != nil {
				vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, st.terrain_index_buffers[slot].allocation)
			}
			vulkan_destroy_buffer_now(&st.terrain_index_buffers[slot])
		}
		if st.terrain_args_buffers[slot].allocation != nil {
			if st.terrain_args_mapped[slot] != nil {
				vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, st.terrain_args_buffers[slot].allocation)
			}
			vulkan_destroy_buffer_now(&st.terrain_args_buffers[slot])
		}
		if st.terrain_bounds_buffers[slot].allocation != nil {
			if st.terrain_bounds_mapped[slot] != nil {
				vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, st.terrain_bounds_buffers[slot].allocation)
			}
			vulkan_destroy_buffer_now(&st.terrain_bounds_buffers[slot])
		}
		if st.terrain_cull_debug_buffers[slot].allocation != nil {
			if st.terrain_cull_debug_mapped[slot] != nil {
				vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, st.terrain_cull_debug_buffers[slot].allocation)
			}
			vulkan_destroy_buffer_now(&st.terrain_cull_debug_buffers[slot])
		}
		if st.terrain_compact_args_buffers[slot].allocation != nil {
			vulkan_destroy_buffer_now(&st.terrain_compact_args_buffers[slot])
		}
		if st.terrain_count_buffers[slot].allocation != nil {
			vulkan_destroy_buffer_now(&st.terrain_count_buffers[slot])
		}
		if st.terrain_chunk_buffers[slot].allocation != nil {
			if st.terrain_chunk_mapped[slot] != nil {
				vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, st.terrain_chunk_buffers[slot].allocation)
			}
			vulkan_destroy_buffer_now(&st.terrain_chunk_buffers[slot])
		}
		if st.terrain_candidate_count_buffers[slot].allocation != nil {
			vulkan_destroy_buffer_now(&st.terrain_candidate_count_buffers[slot])
		}
		if st.terrain_build_count_buffers[slot].allocation != nil {
			vulkan_destroy_buffer_now(&st.terrain_build_count_buffers[slot])
		}
		if st.terrain_prepass_args_buffers[slot].allocation != nil {
			vulkan_destroy_buffer_now(&st.terrain_prepass_args_buffers[slot])
		}
		if st.terrain_prepass_node_buffers[slot].allocation != nil {
			vulkan_destroy_buffer_now(&st.terrain_prepass_node_buffers[slot])
		}
		if st.terrain_prepass_bounds_buffers[slot].allocation != nil {
			vulkan_destroy_buffer_now(&st.terrain_prepass_bounds_buffers[slot])
		}
		if st.terrain_prepass_candidate_count_buffers[slot].allocation != nil {
			vulkan_destroy_buffer_now(&st.terrain_prepass_candidate_count_buffers[slot])
		}
		if st.terrain_prepass_root_buffers[slot].allocation != nil {
			if st.terrain_prepass_root_mapped[slot] != nil {
				vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, st.terrain_prepass_root_buffers[slot].allocation)
			}
			vulkan_destroy_buffer_now(&st.terrain_prepass_root_buffers[slot])
		}
	}
	if st.terrain_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.terrain_pipeline)
	}
	if st.terrain_early_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.terrain_early_pipeline)
	}
	if st.terrain_early_fragment_shader != nil {
		vulkan_backend_destroy_shader_impl(st.terrain_early_fragment_shader)
	}
	if st.terrain_wireframe_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.terrain_wireframe_pipeline)
	}
	if st.terrain_depth_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.terrain_depth_pipeline)
	}
	if st.terrain_shadow_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.terrain_shadow_pipeline)
	}
	if st.terrain_depth_shader != nil {
		vulkan_backend_destroy_shader_impl(st.terrain_depth_shader)
	}
	if st.terrain_overdraw_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.terrain_overdraw_pipeline)
	}
	if st.terrain_overdraw_depth_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.terrain_overdraw_depth_pipeline)
	}
	if st.terrain_overdraw_shader != nil {
		vulkan_backend_destroy_shader_impl(st.terrain_overdraw_shader)
	}
	if st.terrain_generated_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.terrain_generated_pipeline)
	}
	if st.terrain_generated_fragment != nil {
		vulkan_backend_destroy_shader_impl(st.terrain_generated_fragment)
	}
	if st.terrain_generated_early_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.terrain_generated_early_pipeline)
	}
	if st.terrain_generated_early_fragment != nil {
		vulkan_backend_destroy_shader_impl(st.terrain_generated_early_fragment)
	}
	if st.terrain_generated_depth_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.terrain_generated_depth_pipeline)
	}
	if st.terrain_generated_depth_fragment != nil {
		vulkan_backend_destroy_shader_impl(st.terrain_generated_depth_fragment)
	}
	if st.terrain_generated_shadow_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.terrain_generated_shadow_pipeline)
	}
	st.terrain_generated = false
	if st.terrain_fragment_shader != nil {
		vulkan_backend_destroy_shader_impl(st.terrain_fragment_shader)
	}
	if st.terrain_shadow_vertex_shader != nil {
		vulkan_backend_destroy_shader_impl(st.terrain_shadow_vertex_shader)
		st.terrain_shadow_vertex_shader = nil
	}
	if st.terrain_vertex_shader != nil {
		vulkan_backend_destroy_shader_impl(st.terrain_vertex_shader)
	}
	if st.preview_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.preview_pipeline)
	}
	if st.preview_depth_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.preview_depth_pipeline)
	}
	if st.preview_fragment_shader != nil {
		vulkan_backend_destroy_shader_impl(st.preview_fragment_shader)
	}
	if st.preview_vertex_shader != nil {
		vulkan_backend_destroy_shader_impl(st.preview_vertex_shader)
	}
	if st.mesh_pipeline != nil {
		vulkan_backend_destroy_pipeline_impl(st.mesh_pipeline)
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
// debug_lines_alloc_allowed gates the (now large) line buffer to debug and
// editor builds. Release game builds never reserve it.
@(private)
debug_lines_alloc_allowed :: proc() -> bool {
	when ODIN_DEBUG {
		return true
	} else {
		return Core.engine_is_editor()
	}
}

// debug_lines_ensure lazily creates and maps this slot's line buffer on first
// use. Runs on the frame-recording thread before the debug / overlay lines are
// written. A creation failure is latched so it is not retried every frame.
@(private)
DEBUG_LINES_ALLOC_FAILED: bool

@(private)
debug_lines_ensure :: proc(slot: int) -> bool {
	st := &DEBUG_STATE
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false
	if st.buffers[slot].allocation != nil && st.mapped[slot] != nil do return true
	if DEBUG_LINES_ALLOC_FAILED do return false
	if !debug_lines_alloc_allowed() do return false
	buf, created := vulkan_create_buffer(
		DEBUG_LINE_VERTEX_BYTES,
		{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS},
		.CPU_TO_GPU,
	)
	if !created {
		DEBUG_LINES_ALLOC_FAILED = true
		return false
	}
	mapped: rawptr
	if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, buf.allocation, &mapped) != .SUCCESS {
		vulkan_destroy_buffer_now(&buf)
		DEBUG_LINES_ALLOC_FAILED = true
		return false
	}
	st.buffers[slot] = buf
	st.mapped[slot] = mapped
	return true
}

// culling_debug_terrain_color maps a terrain chunk's draw decision to its
// CullingBounds colour: grey = not submitted, red = Hi-Z rejected, blue = drawn.
// A frozen snapshot keeps the occlusion flag captured at freeze time, so red is
// not gated on the live/frozen state.
@(private)
culling_debug_terrain_color :: proc(box: Culling_Debug_Box) -> [4]f32 {
	if box.culled do return {0.5, 0.5, 0.5, 1.0}
	if box.occluded do return {1.8, 0.2, 0.2, 1.0}
	return {0.6, 2.4, 3.6, 1.0}
}

@(private)
debug_lines_build :: proc(slot: int, view: Debug_View) -> (addr: u64, vertex_count: u32) {
	st := &DEBUG_STATE
		if !st.initialized || slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return 0, 0
		if !debug_lines_ensure(slot) do return 0, 0

		verts := cast([^]Debug_Line_Vertex)st.mapped[slot]
		count := 0
		if view == .ChunkBounds {
			for chunk, i in BF_GPU_STATE.module.scene.chunks {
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

		if view == .CullingBounds {
			// Unfrozen: capture live every frame so the frustum tracks the camera.
			// Frozen: capture once on the rising edge into a separate snapshot and
			// draw that untouched copy, so the camera can fly around it without any
			// later capture overwriting the pinned frustum / AABBs.
			snap: ^Culling_Debug_Snapshot
			if CULLING_DEBUG_FROZEN {
				if CULLING_DEBUG_FREEZE_PENDING {
					// Pin the last live snapshot (the state at the freeze click), falling
					// back to a fresh capture if we have never captured one.
					if !CULLING_DEBUG_SNAPSHOT.valid do culling_debug_capture(&CULLING_DEBUG_SNAPSHOT)
					CULLING_DEBUG_FROZEN_SNAPSHOT = CULLING_DEBUG_SNAPSHOT
					CULLING_DEBUG_FREEZE_PENDING = false
				}
				snap = &CULLING_DEBUG_FROZEN_SNAPSHOT
			} else {
				culling_debug_capture(&CULLING_DEBUG_SNAPSHOT)
				snap = &CULLING_DEBUG_SNAPSHOT
			}
			if snap.valid {
				// Orange while pinned, yellow while live: an at-a-glance cue that the
				// freeze toggle actually took effect.
				frustum_color := CULLING_DEBUG_FROZEN ? [4]f32{4.0, 2.2, 0.4, 1.0} : [4]f32{4.0, 3.5, 0.5, 1.0}
				for edge in DEBUG_LINE_EDGES {
					if count + 2 > DEBUG_LINE_MAX_VERTICES do break
					for ci in edge {
						c := snap.frustum[ci]
						verts[count] = Debug_Line_Vertex {
							position = {c[0], c[1], c[2], 1.0},
							color    = frustum_color,
						}
						count += 1
					}
				}
				for bi in 0 ..< snap.count {
					if count + len(DEBUG_LINE_EDGES) * 2 > DEBUG_LINE_MAX_VERTICES do break
					box := snap.boxes[bi]
					color := [4]f32{0.6, 3.0, 0.8, 1.0} // instance inside
					if box.kind == 1 {
						color = culling_debug_terrain_color(box)
					} else {
						switch box.state {
						case 0: color = {4.0, 0.6, 0.6, 1.0} // outside
						case 1: color = {4.0, 2.4, 0.5, 1.0} // straddling
						}
					}
					corners := [8][3]f32 {
						{box.min[0], box.min[1], box.min[2]}, {box.max[0], box.min[1], box.min[2]},
						{box.max[0], box.max[1], box.min[2]}, {box.min[0], box.max[1], box.min[2]},
						{box.min[0], box.min[1], box.max[2]}, {box.max[0], box.min[1], box.max[2]},
						{box.max[0], box.max[1], box.max[2]}, {box.min[0], box.max[1], box.max[2]},
					}
					for edge in DEBUG_LINE_EDGES {
						for ci in edge {
							verts[count] = Debug_Line_Vertex {
								position = {corners[ci][0], corners[ci][1], corners[ci][2], 1.0},
								color    = color,
							}
							count += 1
						}
					}
				}
			}
		}

		overlay_layer_lines_copy(&OVERLAY_LINES, verts, &count, DEBUG_LINE_MAX_VERTICES)
		for &state in OVERLAY_LAYER_LINES {
			overlay_layer_lines_copy(&state, verts, &count, DEBUG_LINE_MAX_VERTICES)
		}

		// The mapping is usually coherent (CPU_TO_GPU); the explicit flush keeps
		// non-coherent heaps correct and is ignored when coherent.
		_ = vma.FlushAllocation(BF_GPU_STATE.vulkan.allocator, st.buffers[slot].allocation, 0, vk.DeviceSize(vk.WHOLE_SIZE))
		return u64(st.buffers[slot].device_address), u32(count)
}

// debug_record_lines draws the chunk-bounds and editor-overlay lines inside the
// traditional HDR scope.
debug_record_lines :: proc(cmd: vk.CommandBuffer) {
		if cmd == {} do return
		view := BF_GPU_STATE.module.debug.view
		include_overlay := view == .ChunkBounds || view == .CullingBounds
		if !include_overlay && overlay_lines_count() == 0 do return
		st := &DEBUG_STATE
		if !st.initialized || st.pipeline == nil do return

		gpu := &BF_GPU_STATE.module.gpu
		camera_index := int(gpu.frame_active_camera)
		if camera_index < 0 || camera_index >= len(gpu.cameras.data) do return
		view_proj := gpu.cameras.data[camera_index].view_proj_vulkan

		slot := int(BF_GPU_STATE.vulkan.frame_index)
		addr, count := debug_lines_build(slot, view)
		if addr == 0 || count == 0 do return

		pipeline, layout := vulkan_pipeline_vk(st.pipeline)
		if pipeline == {} || layout == {} do return

		// The HDR target is already the viewport cell, so the overlay fills it;
		// applying the window-normalised clip again would offset the lines.
		extent := vulkan_traditional_render_extent()
		scissor_rect := vk.Rect2D{offset = {0, 0}, extent = extent}
		vk.CmdSetScissor(cmd, 0, 1, &scissor_rect)

		vulkan_cmd_bind_graphics(cmd, pipeline)
		pc := PC_Debug_Lines {
			vertex_buffer_addr = addr,
			view_proj          = view_proj,
			vertex_count       = count,
		}
		if !vulkan_push_scratch_params(cmd, layout, {.VERTEX, .FRAGMENT}, &pc, size_of(PC_Debug_Lines)) {
			return
		}
		vk.CmdDraw(cmd, count, 1, 0, 0)

		vk.CmdSetScissor(cmd, 0, 1, &scissor_rect)
}

// overlay_mesh_copy_terrain copies layer 0 (the terrain surface) into the
// caller's slot buffer and returns its vertex count.
@(private)
overlay_mesh_copy_terrain :: proc(mapped: rawptr) -> int {
	dst := cast([^]Debug_Line_Vertex)mapped
	sync.mutex_lock(&OVERLAY_MESH.lock)
	n := min(OVERLAY_MESH.count, TERRAIN_MESH_MAX_VERTICES)
	for i in 0 ..< n do dst[i] = OVERLAY_MESH.verts[i]
	sync.mutex_unlock(&OVERLAY_MESH.lock)
	return n
}

// overlay_preview_texture_prepare uploads the shared preview texture list into
// the frame slot's mapped buffer when its epoch moved and returns the buffer
// device address plus the texture count for the preview push constants.
@(private)
overlay_preview_texture_prepare :: proc(st: ^Debug_GPU_State, slot: int) -> (addr: u64, count: u32) {
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return 0, 0
	buf := st.preview_texture_buffers[slot]
	if buf.allocation == nil || buf.device_address == 0 || st.preview_texture_mapped[slot] == nil {
		return 0, 0
	}
	state := &OVERLAY_PREVIEW_TEXTURES
	sync.mutex_lock(&state.lock)
	defer sync.mutex_unlock(&state.lock)
	count = state.count
	if count > 0 && state.epoch != st.preview_texture_epoch[slot] {
		dst := cast([^]u32)st.preview_texture_mapped[slot]
		n := min(int(count), PREVIEW_TEXTURE_MAX_COUNT) * PREVIEW_TEXTURE_SIZE * PREVIEW_TEXTURE_SIZE
		for i in 0 ..< n do dst[i] = state.texels[i]
		_ = vma.FlushAllocation(
			BF_GPU_STATE.vulkan.allocator, buf.allocation, 0, vk.DeviceSize(vk.WHOLE_SIZE),
		)
		st.preview_texture_epoch[slot] = state.epoch
	}
	return u64(buf.device_address), count
}

// terrain_mesh_record draws layer 0 (the terrain surface) with its material
// pipeline, then every preview layer with the textured preview pipeline. Both
// are depth-tested inside the HDR scope. It runs before the line pass so the
// grid drawn by those lines sits on top of the surfaces.
terrain_mesh_record :: proc(cmd: vk.CommandBuffer, use_prepared_depth: bool = false) {
	if cmd == {} do return
	st := &DEBUG_STATE
	if !st.initialized do return
	// Apply a pending graph-derived fragment before drawing this frame.
	terrain_consume_generated()

	slot := int(BF_GPU_STATE.vulkan.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return

	gpu := &BF_GPU_STATE.module.gpu
	camera_index := int(gpu.frame_active_camera)
	if camera_index < 0 || camera_index >= len(gpu.cameras.data) do return
	view_proj := gpu.cameras.data[camera_index].view_proj_vulkan

	// The 3D pass already renders at the viewport-cell resolution (the render
	// extent *is* the clip), so the mesh fills it. Applying the window-normalised
	// clip again would shrink and offset the surface inside the cell whenever
	// the viewport resizes.
	extent := vulkan_traditional_render_extent()
	scissor_rect := vk.Rect2D{offset = {0, 0}, extent = extent}
	vk.CmdSetScissor(cmd, 0, 1, &scissor_rect)

	// Layer 0: the terrain surface. The indexed mega mesh owns the path when it
	// has content; the old non-indexed overlay is the fallback for tools that
	// still publish through overlay_mesh_set.
	indexed_drawn := false
	if terrain_mesh_active() {
		indexed_drawn = terrain_mesh_record_indirect(cmd, nil, use_prepared_depth)
	}
	if !indexed_drawn && st.mesh_mapped[slot] != nil && st.mesh_pipeline != nil {
		n := overlay_mesh_copy_terrain(st.mesh_mapped[slot])
		if n >= 3 {
			_ = vma.FlushAllocation(
				BF_GPU_STATE.vulkan.allocator,
				st.mesh_buffers[slot].allocation,
				0,
				vk.DeviceSize(vk.WHOLE_SIZE),
			)
			// The GPU surface shader reads a height-field root buffer, so a legacy
			// overlay vertex mesh can only be drawn through the debug solid.
			pipeline, layout := vulkan_pipeline_vk(st.mesh_pipeline)
			if pipeline != {} && layout != {} {
				vulkan_cmd_bind_graphics(cmd, pipeline)
				pc := PC_Debug_Lines {
					vertex_buffer_addr = u64(st.mesh_buffers[slot].device_address),
					view_proj          = view_proj,
					vertex_count       = u32(n),
				}
				if !vulkan_push_scratch_params(cmd, layout, {.VERTEX, .FRAGMENT}, &pc, size_of(PC_Debug_Lines)) {
					return
				}
				vk.CmdDraw(cmd, u32(n), 1, 0, 0)
			}
		}
	}

	// Layers 1..7: preview meshes. Layer 4 is the editor overlay layer drawn
	// without depth testing so socket previews stay visible through enclosing
	// geometry; the other layers keep the depth-tested preview pipeline.
	if st.preview_mapped[slot] != nil {
		mapped := cast([^]Core.Overlay_Preview_Vertex)st.preview_mapped[slot]
		pn_other := 0
		if st.preview_depth_pipeline != nil {
			pn_other = overlay_preview_mesh_copy_except(mapped, OVERLAY_MESH_OVERLAY_LAYER)
		}
		pn_overlay := 0
		if st.preview_pipeline != nil {
			pn_overlay = overlay_preview_mesh_copy_layer_into(
				mapped, pn_other, OVERLAY_MESH_OVERLAY_LAYER,
			)
		}
		if pn_other >= 3 || pn_overlay >= 3 {
			_ = vma.FlushAllocation(
				BF_GPU_STATE.vulkan.allocator,
				st.preview_buffers[slot].allocation,
				0,
				vk.DeviceSize(vk.WHOLE_SIZE),
			)
			tex_addr, tex_count := overlay_preview_texture_prepare(st, slot)
			if pn_other >= 3 {
				pipeline, layout := vulkan_pipeline_vk(st.preview_depth_pipeline)
				if pipeline != {} && layout != {} {
					vulkan_cmd_bind_graphics(cmd, pipeline)
					pc := PC_Preview_Mesh {
						vertex_buffer_addr  = u64(st.preview_buffers[slot].device_address),
						texture_buffer_addr = tex_addr,
						view_proj           = view_proj,
						vertex_count        = u32(pn_other),
						texture_count       = tex_count,
						texture_size        = PREVIEW_TEXTURE_SIZE,
					}
					if !vulkan_push_scratch_params(cmd, layout, {.VERTEX, .FRAGMENT}, &pc, size_of(PC_Preview_Mesh)) {
						return
					}
					vk.CmdDraw(cmd, u32(pn_other), 1, 0, 0)
				}
			}
			if pn_overlay >= 3 {
				pipeline, layout := vulkan_pipeline_vk(st.preview_pipeline)
				if pipeline != {} && layout != {} {
					vulkan_cmd_bind_graphics(cmd, pipeline)
					pc := PC_Preview_Mesh {
						vertex_buffer_addr  = u64(st.preview_buffers[slot].device_address),
						texture_buffer_addr = tex_addr,
						view_proj           = view_proj,
						vertex_count        = u32(pn_overlay),
						texture_count       = tex_count,
						texture_size        = PREVIEW_TEXTURE_SIZE,
					}
					if !vulkan_push_scratch_params(cmd, layout, {.VERTEX, .FRAGMENT}, &pc, size_of(PC_Preview_Mesh)) {
						return
					}
					vk.CmdDraw(cmd, u32(pn_overlay), 1, u32(pn_other), 0)
				}
			}
		}
	}

	vk.CmdSetScissor(cmd, 0, 1, &scissor_rect)
}

// terrain_overdraw_record replays the terrain into the additive overdraw target
// so the heightfield contributes to the Overdraw view. The indirect args were
// built by terrain_mesh_prepare_frame earlier in the same frame.
@(private)
terrain_overdraw_record :: proc(cmd: vk.CommandBuffer, depth_test: bool = false) {
	st := &DEBUG_STATE
	if cmd == {} || st.terrain_overdraw_pipeline == nil do return
	if !terrain_mesh_active() do return
	_ = terrain_mesh_record_overdraw(cmd, depth_test)
}

