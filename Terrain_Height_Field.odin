// BF_GPU/Terrain_Height_Field.odin
//
// Whole-world flat terrain heightfield uploaded for GPU consumers that need a
// local ground height rather than one camera ground scalar (weather drift and
// squall cells, precipitation ground contact). Flat maps upload the whole
// source once; tiled maps upload a camera-centred window sampled from the tiled
// source page pool so the shaders can keep sampling the same window layout.

package BF_GPU

import "core:log"
import "core:math"
import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"

TERRAIN_HEIGHT_WINDOW_CELLS :: u32(256)
TERRAIN_HEIGHT_WINDOW_CELL_SIZE :: f32(1.0)
TERRAIN_HEIGHT_WINDOW_MARGIN :: f32(64.0)

@(private)
Terrain_Height_Field_State :: struct {
	buffer:      Vulkan_Buffer,
	mapped:      [^]f32,
	capacity:    int,
	addr:        u64,
	cells:       u32,
	cell_size:   f32,
	origin:      [3]f32,
	revision:    u64,
	have_source: bool,
	// Tiled sources upload a local window; source_* identifies the source so
	// a map/terrain rebuild invalidates the window even when the camera moved.
	tiled:             bool,
	source_cells:      u32,
	source_cell_size:  f32,
	source_origin:     [3]f32,
}

@(private)
TERRAIN_HEIGHT_FIELD_STATE: Terrain_Height_Field_State

@(private)
terrain_height_field_destroy_buffer :: proc() {
	st := &TERRAIN_HEIGHT_FIELD_STATE
	if st.buffer.allocation != nil {
		if st.mapped != nil && BF_GPU_STATE.vulkan.allocator != nil {
			vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, st.buffer.allocation)
		}
		vulkan_destroy_buffer_now(&st.buffer)
	}
	st.mapped = nil
	st.capacity = 0
	st.addr = 0
}

@(private)
terrain_height_field_reserve :: proc(samples: int) -> bool {
	st := &TERRAIN_HEIGHT_FIELD_STATE
	if samples <= st.capacity && st.mapped != nil && st.addr != 0 do return true
	terrain_height_field_destroy_buffer()
	size := vk.DeviceSize(samples) * vk.DeviceSize(size_of(f32))
	buf, ok := vulkan_create_buffer(size, {.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS}, .CPU_TO_GPU)
	if !ok do return false
	mapped: rawptr
	if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, buf.allocation, &mapped) != .SUCCESS || mapped == nil {
		vulkan_destroy_buffer_now(&buf)
		return false
	}
	st.buffer = buf
	st.mapped = cast([^]f32)mapped
	st.capacity = samples
	st.addr = u64(buf.device_address)
	return true
}

vulkan_terrain_height_field_shutdown :: proc() {
	terrain_height_field_destroy_buffer()
	st := &TERRAIN_HEIGHT_FIELD_STATE
	st^ = {}
}

// terrain_height_field_publish writes the window metadata into the frame context.
@(private)
terrain_height_field_publish :: proc(fc: ^Gpu_Frame_Global_Context) {
	st := &TERRAIN_HEIGHT_FIELD_STATE
	fc.terrain_height_buffer_addr = st.addr
	fc.terrain_height_origin_x = st.origin[0]
	fc.terrain_height_origin_z = st.origin[2]
	fc.terrain_height_cell_size = st.cell_size
	fc.terrain_height_cells = st.cells
	fc.terrain_height_valid = 1
	// Non-zero marks a camera-centred tiled window: terrain continues beyond
	// its bounds, so weather coverage must not fade out at the window edge.
	fc.terrain_height_window = st.tiled ? 1 : 0
}

// terrain_height_field_sync uploads the active terrain source when its revision
// changes (flat: whole world, tiled: camera-centred window) and publishes the
// heightfield window into the frame context.
terrain_height_field_sync :: proc(
	fc: ^Gpu_Frame_Global_Context,
	eye: [3]f32,
	have_eye: bool,
) {
	if fc == nil do return
	fc.terrain_height_buffer_addr = 0
	fc.terrain_height_origin_x = 0
	fc.terrain_height_origin_z = 0
	fc.terrain_height_cell_size = 0
	fc.terrain_height_cells = 0
	fc.terrain_height_valid = 0
	fc.terrain_height_window = 0
	st := &TERRAIN_HEIGHT_FIELD_STATE

	// Flat maps: keep the whole-world buffer (one upload per terrain revision).
	samples, cells, cell_size, origin, revision, flat_ok := terrain_mesh_height_source_info(0)
	if flat_ok {
		if !terrain_height_field_reserve(samples) {
			log.warnf("[BF_GPU] terrain height field: buffer allocation failed (%d samples)", samples)
			return
		}
		changed := !st.have_source || st.tiled || st.revision != revision ||
			st.cells != cells || st.origin != origin || st.cell_size != cell_size
		if changed {
			copied_revision, copied := terrain_mesh_height_source_copy(0, st.mapped[:samples])
			if !copied {
				st.have_source = false
				return
			}
			_ = vma.FlushAllocation(
				BF_GPU_STATE.vulkan.allocator,
				st.buffer.allocation,
				0,
				vk.DeviceSize(samples) * vk.DeviceSize(size_of(f32)),
			)
			st.revision = copied_revision
			st.cells = cells
			st.cell_size = cell_size
			st.origin = origin
			st.tiled = false
			st.source_cells = cells
			st.source_cell_size = cell_size
			st.source_origin = origin
			st.have_source = true
		}
		terrain_height_field_publish(fc)
		return
	}

	// Tiled maps: upload a local window around the active camera from the page pool.
	src_cells, src_cell_size, src_origin, src_revision, tiled_ok := terrain_mesh_height_source_tiled_info(0)
	if !tiled_ok {
		st.have_source = false
		return
	}
	if !have_eye {
		st.have_source = false
		return
	}
	window_cells := TERRAIN_HEIGHT_WINDOW_CELLS
	window_cell := TERRAIN_HEIGHT_WINDOW_CELL_SIZE
	extent := f32(window_cells) * window_cell
	half := extent * 0.5
	rebuild := !st.have_source || !st.tiled || st.revision != src_revision ||
		st.source_cells != src_cells || st.source_cell_size != src_cell_size ||
		st.source_origin != src_origin || st.cells != window_cells || st.cell_size != window_cell
	if !rebuild {
		center_x := st.origin[0] + half
		center_z := st.origin[2] + half
		limit := half - TERRAIN_HEIGHT_WINDOW_MARGIN
		if math.abs(eye[0] - center_x) > limit || math.abs(eye[2] - center_z) > limit do rebuild = true
	}
	if rebuild {
		origin_x := math.floor_f32((eye[0] - half) / window_cell) * window_cell
		origin_z := math.floor_f32((eye[2] - half) / window_cell) * window_cell
		window_samples := int(window_cells + 1) * int(window_cells + 1)
		if !terrain_height_field_reserve(window_samples) {
			log.warnf("[BF_GPU] terrain height field: buffer allocation failed (%d samples)", window_samples)
			return
		}
		copied_revision, copied := terrain_mesh_height_source_window_copy(
			0, origin_x, origin_z, window_cell, window_cells, st.mapped[:window_samples],
		)
		if !copied {
			st.have_source = false
			return
		}
		_ = vma.FlushAllocation(
			BF_GPU_STATE.vulkan.allocator,
			st.buffer.allocation,
			0,
			vk.DeviceSize(window_samples) * vk.DeviceSize(size_of(f32)),
		)
		st.revision = copied_revision
		st.cells = window_cells
		st.cell_size = window_cell
		st.origin = {origin_x, src_origin[1], origin_z}
		st.tiled = true
		st.source_cells = src_cells
		st.source_cell_size = src_cell_size
		st.source_origin = src_origin
		st.have_source = true
	}
	terrain_height_field_publish(fc)
}
