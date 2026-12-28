// BF_GPU/Weather_Roof_Field.odin
//
// Automatic weather shelter map. Nearby shadow-casting static geometry is
// rasterised into a mapped host-visible heightfield sheared by the macro wind
// and precipitation fall speed: q = worldXZ + slope * (y - refY). A weather
// point at worldPos is sheltered when the stored roof height at its q is above
// its own Y. Rebuilds only when the scene, shear or camera window changes, so
// destructibles stay covered without authoring work.

package BF_GPU

import "core:math"
import Core "../../Core"
import mth "../../Core/BF_Math"
import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"

WEATHER_ROOF_CELLS :: u32(256)
WEATHER_ROOF_CELL_SIZE :: f32(1.0)
WEATHER_ROOF_EXTENT :: f32(WEATHER_ROOF_CELLS) * WEATHER_ROOF_CELL_SIZE
// Camera must stay this far inside the window edge before a rebuild.
WEATHER_ROOF_MARGIN :: f32(64.0)
WEATHER_ROOF_EMPTY :: f32(-1e30)
WEATHER_ROOF_MAX_SLOPE :: f32(0.85)
WEATHER_ROOF_FALL_SPEED_RAIN :: f32(9.5)
WEATHER_ROOF_FALL_SPEED_SNOW :: f32(1.35)
WEATHER_ROOF_FALL_SPEED_SLEET :: f32(5.8)
WEATHER_ROOF_FALL_SPEED_HAIL :: f32(12.5)
WEATHER_ROOF_FALL_SPEED_DEFAULT :: f32(6.0)

@(private)
Weather_Roof_State :: struct {
	buffer:              Vulkan_Buffer,
	mapped:              [^]f32,
	addr:                u64,
	have_grid:           bool,
	origin_x:            f32,
	origin_z:            f32,
	ref_y:               f32,
	slope:               [2]f32,
	last_scene_live:        u32,
	last_geometry_revision: u64,
}

@(private)
WEATHER_ROOF_STATE: Weather_Roof_State

// Horizontal drift per metre of fall from the macro wind and active
// precipitation type, clamped so slow snow does not cast dry shadows across a
// map.
weather_roof_slope_for :: proc(weather: Core.Day_Weather) -> [2]f32 {
	fall_speed: f32
	switch weather.precip_type {
	case .Rain: fall_speed = WEATHER_ROOF_FALL_SPEED_RAIN
	case .Snow: fall_speed = WEATHER_ROOF_FALL_SPEED_SNOW
	case .Sleet: fall_speed = WEATHER_ROOF_FALL_SPEED_SLEET
	case .Hail: fall_speed = WEATHER_ROOF_FALL_SPEED_HAIL
	case .Dust, .None: fall_speed = WEATHER_ROOF_FALL_SPEED_DEFAULT
	}
	speed := max(weather.wind_speed, 0.0) / max(fall_speed, 0.1)
	sx := math.cos(weather.wind_direction) * speed
	sz := math.sin(weather.wind_direction) * speed
	length := math.sqrt(sx * sx + sz * sz)
	if length > WEATHER_ROOF_MAX_SLOPE {
		scale := WEATHER_ROOF_MAX_SLOPE / length
		sx *= scale
		sz *= scale
	}
	return {sx, sz}
}

@(private)
weather_roof_clear :: proc(grid: []f32) {
	for &value in grid {
		value = WEATHER_ROOF_EMPTY
	}
}

// Intersection of [y0, y1] with the y range whose sheared q lands inside the
// axis span [lo, hi]. Returns false when the cell cannot touch the box.
@(private)
weather_roof_axis_span :: proc(
	q, lo, hi, slope, ref_y, y0, y1: f32,
) -> (ymin, ymax: f32, ok: bool) {
	if math.abs(slope) < 1e-6 {
		if q < lo || q > hi do return 0, 0, false
		return y0, y1, true
	}
	inv := 1.0 / slope
	a := ref_y + (q - lo) * inv
	b := ref_y + (q - hi) * inv
	ymin = max(y0, min(a, b))
	ymax = min(y1, max(a, b))
	return ymin, ymax, ymin <= ymax
}

// Rasterises one world AABB into the sheared map, storing the highest surface Y
// that maps into each cell. Exposed for tests.
weather_roof_raster_box :: proc(
	grid: []f32,
	origin_x, origin_z, cell_size: f32,
	slope: [2]f32,
	ref_y: f32,
	box: mth.AABB,
) {
	n := WEATHER_ROOF_CELLS
	if len(grid) < int(n * n) do return
	if box.max.x < box.min.x || box.max.y < box.min.y || box.max.z < box.min.z do return
	y0 := box.min.y
	y1 := box.max.y
	// Half-cell dilation keeps props narrower than a cell from falling between
	// cell centres.
	cell := max(cell_size, 1e-4)
	half := cell * 0.5
	x0 := box.min.x - half
	x1 := box.max.x + half
	z0 := box.min.z - half
	z1 := box.max.z + half
	sx0 := (y0 - ref_y) * slope[0]
	sx1 := (y1 - ref_y) * slope[0]
	sz0 := (y0 - ref_y) * slope[1]
	sz1 := (y1 - ref_y) * slope[1]
	qx_min := x0 + min(sx0, sx1)
	qx_max := x1 + max(sx0, sx1)
	qz_min := z0 + min(sz0, sz1)
	qz_max := z1 + max(sz0, sz1)

	ix0 := int(math.floor_f32((qx_min - origin_x) / cell))
	ix1 := int(math.floor_f32((qx_max - origin_x) / cell))
	iz0 := int(math.floor_f32((qz_min - origin_z) / cell))
	iz1 := int(math.floor_f32((qz_max - origin_z) / cell))
	ix0 = clamp(ix0, 0, int(n) - 1)
	ix1 = clamp(ix1, 0, int(n) - 1)
	iz0 = clamp(iz0, 0, int(n) - 1)
	iz1 = clamp(iz1, 0, int(n) - 1)
	if ix0 > ix1 || iz0 > iz1 do return

	for iz in iz0 ..= iz1 {
		qz := origin_z + (f32(iz) + 0.5) * cell
		zmin, zmax, zok := weather_roof_axis_span(qz, z0, z1, slope[1], ref_y, y0, y1)
		if !zok do continue
		row := iz * int(n)
		for ix in ix0 ..= ix1 {
			qx := origin_x + (f32(ix) + 0.5) * cell
			xmin, xmax, xok := weather_roof_axis_span(qx, x0, x1, slope[0], ref_y, y0, y1)
			if !xok do continue
			if max(xmin, zmin) > min(xmax, zmax) do continue
			height := min(xmax, zmax)
			index := row + ix
			if height > grid[index] do grid[index] = height
		}
	}
}

// True when the scene change sets can alter static roof geometry. Dynamic
// updates are ignored so animated actors do not rebuild the map every frame.
weather_roof_scene_changed :: proc(scene: ^Render_Scene) -> bool {
	if len(scene.added) > 0 || len(scene.removed) > 0 do return true
	for id in scene.updated {
		slot := render_instance_index(id)
		if int(slot) < len(scene.instances) && .Dynamic in scene.instances[slot].flags do continue
		return true
	}
	return false
}

@(private)
weather_roof_raster_scene :: proc(
	grid: []f32,
	scene: ^Render_Scene,
	origin_x, origin_z, ref_y: f32,
	slope: [2]f32,
) {
	for instance in scene.instances {
		if .Live not_in instance.flags do continue
		if .Cast_Shadow not_in instance.flags do continue
		if .Dynamic in instance.flags || .Pending_Asset in instance.flags do continue
		spatial_index := int(instance.spatial_index)
		if spatial_index >= len(scene.spatial) do continue
		box := scene.spatial[spatial_index].bounds
		// Huge world-spanning boxes (terrain shells, sky/backdrop planes) would
		// roof the whole window; they are not roof geometry.
		if box.max.x - box.min.x > WEATHER_ROOF_EXTENT do continue
		if box.max.z - box.min.z > WEATHER_ROOF_EXTENT do continue
		weather_roof_raster_box(grid, origin_x, origin_z, WEATHER_ROOF_CELL_SIZE, slope, ref_y, box)
	}
}

@(private)
weather_roof_field_reserve :: proc() -> bool {
	st := &WEATHER_ROOF_STATE
	if st.mapped != nil && st.addr != 0 && st.buffer.allocation != nil do return true
	size := vk.DeviceSize(WEATHER_ROOF_CELLS) * vk.DeviceSize(WEATHER_ROOF_CELLS) * vk.DeviceSize(size_of(f32))
	buf, ok := vulkan_create_buffer(size, {.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS}, .CPU_TO_GPU)
	if !ok do return false
	mapped: rawptr
	if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, buf.allocation, &mapped) != .SUCCESS || mapped == nil {
		vulkan_destroy_buffer_now(&buf)
		return false
	}
	st.buffer = buf
	st.mapped = cast([^]f32)mapped
	st.addr = u64(buf.device_address)
	return true
}

vulkan_weather_roof_shutdown :: proc() {
	st := &WEATHER_ROOF_STATE
	if st.buffer.allocation != nil {
		if st.mapped != nil && BF_GPU_STATE.vulkan.allocator != nil {
			vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, st.buffer.allocation)
		}
		vulkan_destroy_buffer_now(&st.buffer)
	}
	st^ = {}
}

// weather_roof_field_sync rebuilds the sheared roof map when the scene, slope,
// store or camera window changes, then publishes it to the frame context.
weather_roof_field_sync :: proc(
	fc: ^Gpu_Frame_Global_Context,
	s: ^Module_State,
	eye: [3]f32,
	have_eye: bool,
) {
	if fc == nil do return
	fc.weather_roof_buffer_addr = 0
	fc.weather_roof_origin_x = 0
	fc.weather_roof_origin_z = 0
	fc.weather_roof_cell_size = 0
	fc.weather_roof_cells = 0
	fc.weather_roof_valid = 0
	fc.weather_roof_slope_x = 0
	fc.weather_roof_slope_z = 0
	fc.weather_roof_ref_y = 0
	if s == nil || !have_eye do return
	if !weather_roof_field_reserve() do return

	st := &WEATHER_ROOF_STATE
	slope := weather_roof_slope_for(s.weather)
	scene_changed := !st.have_grid ||
		st.last_scene_live != s.scene.live_count ||
		weather_roof_scene_changed(&s.scene) ||
		st.last_geometry_revision != s.store.geometry_revision ||
		st.slope != slope
	need_rebuild := scene_changed
	if !need_rebuild {
		qx := eye[0] + slope[0] * (eye[1] - st.ref_y)
		qz := eye[2] + slope[1] * (eye[1] - st.ref_y)
		center_x := st.origin_x + WEATHER_ROOF_EXTENT * 0.5
		center_z := st.origin_z + WEATHER_ROOF_EXTENT * 0.5
		limit := WEATHER_ROOF_EXTENT * 0.5 - WEATHER_ROOF_MARGIN
		if math.abs(qx - center_x) > limit || math.abs(qz - center_z) > limit {
			need_rebuild = true
		}
	}
	if need_rebuild {
		count := int(WEATHER_ROOF_CELLS * WEATHER_ROOF_CELLS)
		grid := st.mapped[:count]
		weather_roof_clear(grid)
		ref_y := eye[1]
		origin_x := math.floor_f32((eye[0] - WEATHER_ROOF_EXTENT * 0.5) / WEATHER_ROOF_CELL_SIZE) *
			WEATHER_ROOF_CELL_SIZE
		origin_z := math.floor_f32((eye[2] - WEATHER_ROOF_EXTENT * 0.5) / WEATHER_ROOF_CELL_SIZE) *
			WEATHER_ROOF_CELL_SIZE
		weather_roof_raster_scene(grid, &s.scene, origin_x, origin_z, ref_y, slope)
		_ = vma.FlushAllocation(
			BF_GPU_STATE.vulkan.allocator,
			st.buffer.allocation,
			0,
			vk.DeviceSize(count) * vk.DeviceSize(size_of(f32)),
		)
		st.origin_x = origin_x
		st.origin_z = origin_z
		st.ref_y = ref_y
		st.slope = slope
		st.last_scene_live = s.scene.live_count
		st.last_geometry_revision = s.store.geometry_revision
		st.have_grid = true
	}
	fc.weather_roof_buffer_addr = st.addr
	fc.weather_roof_origin_x = st.origin_x
	fc.weather_roof_origin_z = st.origin_z
	fc.weather_roof_cell_size = WEATHER_ROOF_CELL_SIZE
	fc.weather_roof_cells = WEATHER_ROOF_CELLS
	fc.weather_roof_valid = st.addr != 0 ? 1 : 0
	fc.weather_roof_slope_x = st.slope[0]
	fc.weather_roof_slope_z = st.slope[1]
	fc.weather_roof_ref_y = st.ref_y
}

// CPU mirror of the shader roof query, used by tests.
weather_roof_sheltered_cpu :: proc(
	grid: []f32,
	origin_x, origin_z, cell_size: f32,
	slope: [2]f32,
	ref_y: f32,
	world_pos: [3]f32,
) -> bool {
	n := int(WEATHER_ROOF_CELLS)
	if len(grid) < n * n do return false
	qx := world_pos[0] + slope[0] * (world_pos[1] - ref_y)
	qz := world_pos[2] + slope[1] * (world_pos[1] - ref_y)
	fx := (qx - origin_x) / max(cell_size, 1e-4)
	fz := (qz - origin_z) / max(cell_size, 1e-4)
	if fx < 0 || fz < 0 || fx >= f32(n) || fz >= f32(n) do return false
	ix := int(fx)
	iz := int(fz)
	return grid[iz * n + ix] > world_pos[1] + 0.02
}
