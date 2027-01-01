// BF_GPU/Wind_Field.odin
//
// World wind field for stateless GPU foliage wind. The macro wind is sampled
// on a 64x64 grid of 128 m cells (matching Core.atmosphere_wind_at's cell
// hash) and uploaded as vec4 cells: (windX, windZ, gust, unused). The grid
// rebakes when the 12-hour macro window changes or the camera leaves the
// window; nothing is simulated per frame.
//
// The 12-hour recalculation also refreshes every resident ECS chunk cell's
// wind vector near the camera so chunk-wind consumers (rigs, scripts) stay in
// step with the GPU field.

package BF_GPU

import "core:math"
import Core "../../Core"
import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"

WIND_FIELD_SIZE :: u32(64)
WIND_FIELD_CELL_SIZE :: f32(128.0)
WIND_FIELD_EXTENT :: WIND_FIELD_CELL_SIZE * f32(WIND_FIELD_SIZE)
WIND_FIELD_ECS_REFRESH_RADIUS :: f32(2048.0)
WIND_FIELD_ECS_CHUNK_STEP :: f32(64.0)
// Mirrors the calm early-out threshold in FoliageWind.glsl.
WIND_FIELD_ACTIVE_MIN_SPEED :: f32(0.02)

@(private)
Wind_Field_State :: struct {
	buffer:     Vulkan_Buffer,
	mapped:     [^]f32,
	addr:       u64,
	origin_x:   f32,
	origin_z:   f32,
	initialized: bool,
	have_key:   bool,
	last_seed:  u64,
	last_bucket: i64,
	last_dir:   f32,
	last_speed: f32,
	// Largest horizontal speed over the baked grid cells (m/s).
	max_speed:  f32,
	ecs_pending: bool,
	ecs_valid:   bool,
	ecs_eye_x:   f32,
	ecs_eye_z:   f32,
}

@(private)
WIND_FIELD_STATE: Wind_Field_State

@(private)
wind_field_rebuild_ecs :: proc(atmo: Core.Atmosphere_Settings, eye: [3]f32) {
	step := WIND_FIELD_ECS_CHUNK_STEP
	span := WIND_FIELD_ECS_REFRESH_RADIUS
	min_x := math.floor_f32((eye[0] - span) / step) * step
	max_x := math.ceil_f32((eye[0] + span) / step) * step
	min_z := math.floor_f32((eye[2] - span) / step) * step
	max_z := math.ceil_f32((eye[2] + span) / step) * step
	for x := min_x; x <= max_x; x += step {
		for z := min_z; z <= max_z; z += step {
			pos := [3]f32{x + step * 0.5, 0, z + step * 0.5}
			wind := Core.atmosphere_wind_at(atmo, pos)
			_ = Core.engine_ecs_set_wind_at_position(pos, wind)
		}
	}
}

@(private)
wind_field_rebuild_grid :: proc(atmo: Core.Atmosphere_Settings, eye: [3]f32) {
	st := &WIND_FIELD_STATE
	if !st.initialized || st.mapped == nil do return
	half := WIND_FIELD_EXTENT * 0.5
	st.origin_x = math.floor_f32((eye[0] - half) / WIND_FIELD_CELL_SIZE) * WIND_FIELD_CELL_SIZE
	st.origin_z = math.floor_f32((eye[2] - half) / WIND_FIELD_CELL_SIZE) * WIND_FIELD_CELL_SIZE
	macro_speed := max(atmo.wind_speed, 0.1)
	max_speed: f32 = 0
	n := int(WIND_FIELD_SIZE)
	for z in 0 ..< n {
		cz := st.origin_z + (f32(z) + 0.5) * WIND_FIELD_CELL_SIZE
		for x in 0 ..< n {
			cx := st.origin_x + (f32(x) + 0.5) * WIND_FIELD_CELL_SIZE
			wind := Core.atmosphere_wind_at(atmo, {cx, 0, cz})
			speed := math.sqrt(wind[0] * wind[0] + wind[2] * wind[2])
			if speed > max_speed do max_speed = speed
			gust := clamp(speed / macro_speed, 0.4, 1.6)
			o := (z * n + x) * 4
			st.mapped[o + 0] = wind[0]
			st.mapped[o + 1] = wind[2]
			st.mapped[o + 2] = gust
			st.mapped[o + 3] = 0
		}
	}
	st.max_speed = max_speed
	_ = vma.FlushAllocation(
		BF_GPU_STATE.vulkan.allocator,
		st.buffer.allocation,
		0,
		vk.DeviceSize(WIND_FIELD_SIZE) * vk.DeviceSize(WIND_FIELD_SIZE) * vk.DeviceSize(4 * size_of(f32)),
	)
}

@(private)
wind_field_init :: proc() -> bool {
	st := &WIND_FIELD_STATE
	if st.initialized do return true
	if BF_GPU_STATE.vulkan.device == nil || BF_GPU_STATE.vulkan.allocator == nil do return false
	size := vk.DeviceSize(WIND_FIELD_SIZE) * vk.DeviceSize(WIND_FIELD_SIZE) * vk.DeviceSize(4 * size_of(f32))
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
	st.initialized = true
	st.have_key = false
	return true
}

vulkan_wind_field_shutdown :: proc() {
	st := &WIND_FIELD_STATE
	if st.initialized && st.buffer.allocation != nil {
		if st.mapped != nil && BF_GPU_STATE.vulkan.allocator != nil {
			vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, st.buffer.allocation)
		}
		vulkan_destroy_buffer_now(&st.buffer)
	}
	st^ = {}
}

// wind_field_sync updates the GPU wind grid and the 12-hour ECS chunk wind
// recalculation, then publishes the grid window into the frame context.
wind_field_sync :: proc(
	fc: ^Gpu_Frame_Global_Context,
	atmo: Core.Atmosphere_Settings,
	eye: [3]f32,
	have_eye: bool,
) {
	if fc == nil do return
	fc.wind_field_buffer_addr = 0
	fc.wind_field_origin_x = 0
	fc.wind_field_origin_z = 0
	fc.wind_field_cell_size = WIND_FIELD_CELL_SIZE
	fc.wind_field_size = 0
	fc.wind_field_valid = 0
	if !wind_field_init() do return

	st := &WIND_FIELD_STATE
	bucket := i64(math.floor(f64(atmo.time_of_day) / 12.0))
	key_changed := !st.have_key ||
		st.last_seed != atmo.day_seed ||
		st.last_bucket != bucket ||
		st.last_dir != atmo.wind_direction ||
		st.last_speed != atmo.wind_speed
	need_grid := key_changed
	if have_eye && !need_grid {
		half := WIND_FIELD_EXTENT * 0.5
		center_x := st.origin_x + half
		center_z := st.origin_z + half
		if math.abs(eye[0] - center_x) > half * 0.5 || math.abs(eye[2] - center_z) > half * 0.5 {
			need_grid = true
		}
	}
	if key_changed {
		st.last_seed = atmo.day_seed
		st.last_bucket = bucket
		st.last_dir = atmo.wind_direction
		st.last_speed = atmo.wind_speed
		st.have_key = true
		st.ecs_pending = true
	}
	if have_eye && (st.ecs_pending || !st.ecs_valid ||
	   math.abs(eye[0] - st.ecs_eye_x) > WIND_FIELD_ECS_REFRESH_RADIUS * 0.5 ||
	   math.abs(eye[2] - st.ecs_eye_z) > WIND_FIELD_ECS_REFRESH_RADIUS * 0.5) {
		wind_field_rebuild_ecs(atmo, eye)
		st.ecs_pending = false
		st.ecs_valid = true
		st.ecs_eye_x = eye[0]
		st.ecs_eye_z = eye[2]
	}
	if need_grid {
		target_eye := have_eye ? eye : [3]f32{0, 0, 0}
		wind_field_rebuild_grid(atmo, target_eye)
	}
	fc.wind_field_buffer_addr = st.addr
	fc.wind_field_origin_x = st.origin_x
	fc.wind_field_origin_z = st.origin_z
	fc.wind_field_cell_size = WIND_FIELD_CELL_SIZE
	fc.wind_field_size = WIND_FIELD_SIZE
	fc.wind_field_valid = st.addr != 0 ? 1 : 0
}

// Unused helper kept for tests and future wind tooling.
wind_field_sample_cpu :: proc(atmo: Core.Atmosphere_Settings, position: [3]f32) -> [4]f32 {
	wind := Core.atmosphere_wind_at(atmo, position)
	speed := math.sqrt(wind[0] * wind[0] + wind[2] * wind[2])
	macro := max(atmo.wind_speed, 0.1)
	return {wind[0], wind[2], clamp(speed / macro, 0.4, 1.6), 0}
}

// wind_field_active reports whether the frame's wind input (the baked grid, or
// the macro sky wind when the grid is unavailable) has any cell at or above the
// shader's calm threshold. Below it FoliageWind.glsl returns identity, so wind
// foliage casters do not move and cached dynamic shadow layers stay exact.
wind_field_active :: proc() -> bool {
	fc := &BF_GPU_STATE.module.frame_ctx.frame_ctx
	st := &WIND_FIELD_STATE
	if st.initialized && st.addr != 0 && fc.wind_field_valid != 0 && fc.wind_field_size > 0 {
		return st.max_speed >= WIND_FIELD_ACTIVE_MIN_SPEED
	}
	speed := math.sqrt(fc.sky_wind_x * fc.sky_wind_x + fc.sky_wind_z * fc.sky_wind_z)
	return speed >= WIND_FIELD_ACTIVE_MIN_SPEED
}
