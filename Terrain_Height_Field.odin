// BF_GPU/Terrain_Height_Field.odin
//
// Whole-world flat terrain heightfield uploaded for GPU consumers that need a
// local ground height rather than one camera ground scalar (weather drift and
// squall cells, precipitation ground contact). Re-uploads only when the active
// terrain source's revision/window changes. Tiled maps leave it invalid and the
// shaders fall back to weather_drift_base.

package BF_GPU

import "core:log"
import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"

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

// terrain_height_field_sync uploads the active terrain source when its revision
// changes and publishes the heightfield window into the frame context.
terrain_height_field_sync :: proc(fc: ^Gpu_Frame_Global_Context) {
	if fc == nil do return
	fc.terrain_height_buffer_addr = 0
	fc.terrain_height_origin_x = 0
	fc.terrain_height_origin_z = 0
	fc.terrain_height_cell_size = 0
	fc.terrain_height_cells = 0
	fc.terrain_height_valid = 0
	st := &TERRAIN_HEIGHT_FIELD_STATE
	samples, cells, cell_size, origin, revision, ok := terrain_mesh_height_source_info(0)
	if !ok {
		st.have_source = false
		return
	}
	if !terrain_height_field_reserve(samples) {
		log.warnf("[BF_GPU] terrain height field: buffer allocation failed (%d samples)", samples)
		return
	}
	if !st.have_source || st.revision != revision || st.cells != cells || st.origin != origin || st.cell_size != cell_size {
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
		st.have_source = true
	}
	fc.terrain_height_buffer_addr = st.addr
	fc.terrain_height_origin_x = origin[0]
	fc.terrain_height_origin_z = origin[2]
	fc.terrain_height_cell_size = cell_size
	fc.terrain_height_cells = cells
	fc.terrain_height_valid = 1
}
