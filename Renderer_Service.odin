// Renderer SDK service: applications drive cameras, query scene bounds, and
// read stats through Core.SDK; they never import BF_GPU or BF_ECS.

package BF_GPU

import "core:fmt"
import "core:log"
import "core:os"
import "core:math"
import "../../Core"
import mth "../../Core/BF_Math"
import ECS "../BF_ECS"
import ode "../BF_ECS/ode_ecs/src"

@(private)
normalize_or :: proc(v: mth.Vec3, fallback: mth.Vec3, eps: f32 = 0) -> mth.Vec3 {
	l := mth.vec3_len(v)
	if l <= eps do return fallback
	return {v.x / l, v.y / l, v.z / l}
}

entity_from_handle :: #force_inline proc(handle: Core.Entity_Handle) -> ECS.Entity {
	if handle == Core.ENTITY_HANDLE_INVALID do return ECS.ENTITY_INVALID
	return transmute(ECS.Entity)i64(handle)
}

handle_from_entity :: #force_inline proc(entity: ECS.Entity) -> Core.Entity_Handle {
	if entity == ECS.ENTITY_INVALID do return Core.ENTITY_HANDLE_INVALID
	return Core.Entity_Handle(transmute(i64)entity)
}

camera_world_from_desc :: proc(desc: ^Core.Camera_Desc) -> mth.Mat4 {
	pos := mth.Vec3{desc.position[0], desc.position[1], desc.position[2]}
	target := mth.Vec3{desc.target[0], desc.target[1], desc.target[2]}
	up := mth.Vec3{desc.up[0], desc.up[1], desc.up[2]}
	if up == (mth.Vec3{}) do up = {0, 1, 0}

	forward := normalize_or(mth.vec3_sub(target, pos), {0, 0, -1})
	right := normalize_or(mth.vec3_cross(forward, up), {1, 0, 0})
	true_up := mth.vec3_cross(right, forward)

	return mth.Mat4 {
		right.x, right.y, right.z, 0,
		true_up.x, true_up.y, true_up.z, 0,
		-forward.x, -forward.y, -forward.z, 0,
		pos.x, pos.y, pos.z, 1,
	}
}

camera_component_from_desc :: proc(desc: ^Core.Camera_Desc) -> ECS.Camera {
	// aspect 0 means "track the live viewport". Baking the ratio here would freeze
	// it across window resizes until the next camera update.
	out := ECS.Camera {
		projection   = .Perspective,
		fov_y        = desc.fov_y > 0 ? desc.fov_y : 1.0471976,
		aspect       = max(desc.aspect, 0),
		near_plane   = desc.near_plane > 0 ? desc.near_plane : 0.1,
		far_plane    = desc.far_plane > desc.near_plane ? desc.far_plane : 2000.0,
		ortho_height = desc.ortho_height > 0 ? desc.ortho_height : 10.0,
		exposure     = desc.exposure > 0 ? desc.exposure : 1.0,
	}
	if desc.orthographic do out.projection = .Orthographic
	return out
}

light_type_from_desc :: proc(kind: Core.Light_Kind) -> ECS.Light_Type {
	switch kind {
	case .Directional: return .Directional
	case .Point:       return .Point
	case .Spot:        return .Spot
	case .Area:        return .Area
	}
	return .Point
}

light_component_from_desc :: proc(desc: ^Core.Light_Desc) -> ECS.Light {
	return ECS.Light {
		type         = light_type_from_desc(desc.kind),
		color        = mth.Vec3{desc.color[0], desc.color[1], desc.color[2]},
		intensity    = desc.intensity,
		range        = desc.range,
		inner_cone   = desc.inner_cone,
		outer_cone   = desc.outer_cone,
		casts_shadow = desc.casts_shadow,
	}
}

// Extraction reads the light's forward axis from the entity matrix (-Z), so the
// world basis's -Z column points along the requested direction.
light_world_from_desc :: proc(desc: ^Core.Light_Desc) -> mth.Mat4 {
	pos := mth.Vec3{desc.position[0], desc.position[1], desc.position[2]}
	dir := normalize_or(
		mth.Vec3{desc.direction[0], desc.direction[1], desc.direction[2]},
		{0, 0, -1},
		1e-6,
	)

	z := mth.Vec3{-dir.x, -dir.y, -dir.z}
	up := mth.Vec3{0, 1, 0}
	if math.abs(z.y) > 0.99 do up = {1, 0, 0}

	x := normalize_or(mth.vec3_cross(up, z), {1, 0, 0})
	y := mth.vec3_cross(z, x)

	return mth.Mat4 {
		x.x, x.y, x.z, 0,
		y.x, y.y, y.z, 0,
		z.x, z.y, z.z, 0,
		pos.x, pos.y, pos.z, 1,
	}
}

renderer_service_camera_create :: proc(desc: ^Core.Camera_Desc) -> Core.Entity_Handle {
	s := &BF_GPU_STATE.module
	if !s.initialized || s.world == nil || desc == nil do return Core.ENTITY_HANDLE_INVALID

	entity := ECS.entity_create(&s.world.entities)
	if entity == ECS.ENTITY_INVALID do return Core.ENTITY_HANDLE_INVALID

	transform, transform_err := ode.add_component(&s.world.builtin.transform, entity)
	camera, camera_err := ode.add_component(&s.world.builtin.camera, entity)
	if transform_err != nil || camera_err != nil do return Core.ENTITY_HANDLE_INVALID

	transform.local.position = {desc.position[0], desc.position[1], desc.position[2]}
	transform.local.rotation = quaternion(w = 1, x = 0, y = 0, z = 0)
	transform.local.scale = {1, 1, 1}
	transform.world = camera_world_from_desc(desc)
	transform.previous_world = transform.world
	transform.dirty = false
	camera^ = camera_component_from_desc(desc)

	if desc.make_active {
		active, active_err := ode.add_component(&s.world.builtin.camera_active, entity)
		if active_err != nil do return Core.ENTITY_HANDLE_INVALID
		active.value = true
	}

	_ = renderer_register_camera(entity)
	if desc.make_active do _ = renderer_set_active_camera(entity)
	if desc.make_main do _ = renderer_set_main_camera(entity)
	return handle_from_entity(entity)
}

renderer_service_camera_destroy :: proc(handle: Core.Entity_Handle) -> bool {
	s := &BF_GPU_STATE.module
	if !s.initialized || s.world == nil do return false
	entity := entity_from_handle(handle)
	if entity == ECS.ENTITY_INVALID do return false
	_ = renderer_unregister_camera(entity)
	target := entity
	return ECS.world_destroy_entity(s.world, &target)
}

renderer_service_camera_update :: proc(handle: Core.Entity_Handle, desc: ^Core.Camera_Desc) -> bool {
	s := &BF_GPU_STATE.module
	if !s.initialized || s.world == nil || desc == nil do return false
	entity := entity_from_handle(handle)
	if entity == ECS.ENTITY_INVALID do return false

	transform := ECS.table_get_component(&s.world.builtin.transform, entity)
	camera := ECS.table_get_component(&s.world.builtin.camera, entity)
	if transform == nil || camera == nil do return false

	transform.local.position = {desc.position[0], desc.position[1], desc.position[2]}
	transform.previous_world = transform.world
	transform.world = camera_world_from_desc(desc)
	transform.dirty = false
	camera^ = camera_component_from_desc(desc)
	return true
}

renderer_service_camera_set_active :: proc(handle: Core.Entity_Handle) -> bool {
	return renderer_set_active_camera(entity_from_handle(handle))
}

renderer_service_camera_set_main :: proc(handle: Core.Entity_Handle) -> bool {
	return renderer_set_main_camera(entity_from_handle(handle))
}

// Creates the renderer-owned default camera when none exists; authored cameras
// always win. Idempotent.
renderer_ensure_fallback_camera :: proc(state: ^Module_State) {
	if state == nil || state.world == nil || len(state.cameras) > 0 do return
	if os.get_env_alloc("BF_GPU_NO_FALLBACK_CAMERA", context.temp_allocator) == "1" do return

	entity := ECS.entity_create(&state.world.entities)
	if entity == ECS.ENTITY_INVALID {
		fmt.printfln("[BF_GPU] fallback camera: could not create entity")
		return
	}

	transform, transform_err := ode.add_component(&state.world.builtin.transform, entity)
	if transform_err != nil || transform == nil {
		fmt.printfln("[BF_GPU] fallback camera: transform component failed")
		return
	}
	desc := Core.Camera_Desc {
		position = {0, 6, -22},
		target   = {0, 6, -21},
		up       = {0, 1, 0},
		fov_y    = 60.0 * 3.14159265 / 180.0,
	}
	transform.local.position = {0, 6, -22}
	transform.local.rotation = quaternion(w = 0, x = 0, y = 1, z = 0)
	transform.local.scale = {1, 1, 1}
	transform.world = camera_world_from_desc(&desc)
	transform.previous_world = transform.world
	transform.dirty = false

	camera, camera_err := ode.add_component(&state.world.builtin.camera, entity)
	if camera_err != nil || camera == nil {
		fmt.printfln("[BF_GPU] fallback camera: camera component failed")
		return
	}
	camera^ = camera_component_from_desc(&desc)

	active, active_err := ode.add_component(&state.world.builtin.camera_active, entity)
	if active_err != nil || active == nil {
		fmt.printfln("[BF_GPU] fallback camera: camera_active component failed")
		return
	}
	active.value = true

	append(&state.cameras, entity)
	state.fallback_camera = entity
	state.has_fallback_camera = true
	fmt.printfln("[BF_GPU] created fallback camera entity")
}

// renderer_frame_fallback_camera keeps the renderer-owned default camera at
// the active map's player spawn while no authored camera exists. A fixed
// origin-relative default sits underground on maps whose terrain is authored
// above the origin, and copying the spawn's full rotation can roll the view
// upside down; the fallback keeps a level horizon and only takes the spawn's
// yaw. Without a spawn it frames the scene bounds from above.
renderer_frame_fallback_camera :: proc(state: ^Module_State) {
	if state == nil || state.world == nil || !state.has_fallback_camera do return
	if len(state.cameras) != 1 || state.cameras[0] != state.fallback_camera do return

	eye: mth.Vec3
	forward: mth.Vec3
	fov := f32(60.0 * 3.141592653589793 / 180.0)
	have_pose := false

	node := Core.engine_spawn_node_find_player_spawn()
	if node != Core.ENTITY_HANDLE_INVALID {
		tr: Core.Map_DB_Transform
		if Core.engine_ecs_get_transform(node, &tr) {
			eye = mth.Vec3{tr.position[0], tr.position[1] + 1.6, tr.position[2]}
			m := mth.mat4_from_trs({}, tr.rotation, {1, 1, 1})
			candidate := mth.Vec3{-m[8], -m[9], -m[10]}
			// Keep only the horizontal yaw so a rolled/pitched spawn cannot flip
			// the initial view; the horizon stays level.
			horizontal := mth.Vec3{candidate.x, 0, candidate.z}
			if mth.vec3_len(horizontal) > 1e-4 {
				forward = mth.vec3_norm(horizontal)
			} else {
				forward = {0, 0, -1}
			}
			have_pose = true
		}
	}

	if !have_pose {
		if !state.scene_bounds_valid do return
		center := mth.Vec3{
			(state.scene_bounds_min.x + state.scene_bounds_max.x) * 0.5,
			(state.scene_bounds_min.y + state.scene_bounds_max.y) * 0.5,
			(state.scene_bounds_min.z + state.scene_bounds_max.z) * 0.5,
		}
		radius := mth.vec3_len(mth.vec3_sub(state.scene_bounds_max, state.scene_bounds_min)) * 0.5
		if !(radius > 1e-3) do return
		// Side-on establishing view: keep the camera near horizon height so the
		// sky and atmospheric horizon are visible instead of looking down at the
		// terrain (which sampled the sky-view LUT's below-horizon half).
		dist := radius / max(f32(math.tan(f64(fov) * 0.5)), 0.1) * 1.05
		direction := mth.vec3_norm(mth.Vec3{-0.35, 0.0, 1.0})
		eye = mth.Vec3{
			center.x + direction.x * dist,
			center.y + radius * 0.35,
			center.z + direction.z * dist,
		}
		forward = mth.vec3_norm(center - eye)
		have_pose = true
	}
	if !have_pose do return

	desc := Core.Camera_Desc {
		position    = eye,
		target      = eye + forward,
		up          = {0, 1, 0},
		fov_y       = fov,
		near_plane  = 0.1,
		far_plane   = 2000,
		make_active = true,
		make_main   = true,
	}
	transform := ECS.table_get_component(&state.world.builtin.transform, state.fallback_camera)
	camera := ECS.table_get_component(&state.world.builtin.camera, state.fallback_camera)
	if transform == nil || camera == nil do return
	transform.local.position = desc.position
	transform.previous_world = transform.world
	transform.world = camera_world_from_desc(&desc)
	transform.dirty = false
	camera.fov_y = desc.fov_y
	camera.near_plane = desc.near_plane
	camera.far_plane = desc.far_plane
}

renderer_service_light_create :: proc(desc: ^Core.Light_Desc) -> Core.Entity_Handle {
	s := &BF_GPU_STATE.module
	if !s.initialized || s.world == nil || desc == nil do return Core.ENTITY_HANDLE_INVALID

	entity := ECS.entity_create(&s.world.entities)
	if entity == ECS.ENTITY_INVALID do return Core.ENTITY_HANDLE_INVALID

	transform, transform_err := ode.add_component(&s.world.builtin.transform, entity)
	light, light_err := ode.add_component(&s.world.builtin.light, entity)
	if transform_err != nil || light_err != nil do return Core.ENTITY_HANDLE_INVALID

	transform.local.position = {desc.position[0], desc.position[1], desc.position[2]}
	transform.local.rotation = quaternion(w = 1, x = 0, y = 0, z = 0)
	transform.local.scale = {1, 1, 1}
	transform.world = light_world_from_desc(desc)
	transform.previous_world = transform.world
	transform.dirty = false
	light^ = light_component_from_desc(desc)

	_ = renderer_register_light(entity)
	return handle_from_entity(entity)
}

renderer_service_light_destroy :: proc(handle: Core.Entity_Handle) -> bool {
	s := &BF_GPU_STATE.module
	if !s.initialized || s.world == nil do return false
	entity := entity_from_handle(handle)
	if entity == ECS.ENTITY_INVALID do return false
	_ = renderer_unregister_light(entity)
	target := entity
	return ECS.world_destroy_entity(s.world, &target)
}

renderer_service_light_update :: proc(handle: Core.Entity_Handle, desc: ^Core.Light_Desc) -> bool {
	s := &BF_GPU_STATE.module
	if !s.initialized || s.world == nil || desc == nil do return false
	entity := entity_from_handle(handle)
	if entity == ECS.ENTITY_INVALID do return false

	transform := ECS.table_get_component(&s.world.builtin.transform, entity)
	light := ECS.table_get_component(&s.world.builtin.light, entity)
	if transform == nil || light == nil do return false

	transform.local.position = {desc.position[0], desc.position[1], desc.position[2]}
	transform.previous_world = transform.world
	transform.world = light_world_from_desc(desc)
	transform.dirty = false
	light^ = light_component_from_desc(desc)
	return true
}

renderer_service_set_viewport :: proc(w, h: f32) {
	renderer_set_viewport(w, h)
}

particle_component_from_desc :: proc(desc: ^Core.Particle_Desc) -> ECS.Particle_Emitter {
	return ECS.Particle_Emitter {
		seed          = desc.seed,
		enabled       = desc.enabled,
		rate          = desc.rate,
		lifetime      = desc.lifetime,
		max_particles = desc.max_particles,
		speed         = desc.speed,
		spread        = desc.spread,
		size          = desc.size,
		color         = mth.Vec3{desc.color[0], desc.color[1], desc.color[2]},
		gravity       = mth.Vec3{desc.gravity[0], desc.gravity[1], desc.gravity[2]},
		drag          = desc.drag,
		atlas_index   = desc.atlas_index,
		blend         = ECS.Particle_Blend(desc.blend),
	}
}

renderer_service_particle_create :: proc(desc: ^Core.Particle_Desc) -> Core.Entity_Handle {
	s := &BF_GPU_STATE.module
	if !s.initialized || s.world == nil || desc == nil do return Core.ENTITY_HANDLE_INVALID

	entity := ECS.entity_create(&s.world.entities)
	if entity == ECS.ENTITY_INVALID do return Core.ENTITY_HANDLE_INVALID

	transform, transform_err := ode.add_component(&s.world.builtin.transform, entity)
	emitter, emitter_err := ode.add_component(&s.world.builtin.particle_emitter, entity)
	if transform_err != nil || emitter_err != nil do return Core.ENTITY_HANDLE_INVALID

	position := mth.Vec3{desc.position[0], desc.position[1], desc.position[2]}
	transform.local.position = position
	transform.local.rotation = quaternion(w = 1, x = 0, y = 0, z = 0)
	transform.local.scale = {1, 1, 1}
	transform.world = mat4_from_trs(transform.local.position, transform.local.rotation, transform.local.scale)
	transform.previous_world = transform.world
	transform.dirty = false
	emitter^ = particle_component_from_desc(desc)

	_ = renderer_register_particle_emitter(entity)
	return handle_from_entity(entity)
}

renderer_service_particle_destroy :: proc(handle: Core.Entity_Handle) -> bool {
	s := &BF_GPU_STATE.module
	if !s.initialized || s.world == nil do return false
	entity := entity_from_handle(handle)
	if entity == ECS.ENTITY_INVALID do return false
	_ = renderer_unregister_particle_emitter(entity)
	target := entity
	return ECS.world_destroy_entity(s.world, &target)
}

renderer_service_particle_update :: proc(handle: Core.Entity_Handle, desc: ^Core.Particle_Desc) -> bool {
	s := &BF_GPU_STATE.module
	if !s.initialized || s.world == nil || desc == nil do return false
	entity := entity_from_handle(handle)
	if entity == ECS.ENTITY_INVALID do return false

	transform := ECS.table_get_component(&s.world.builtin.transform, entity)
	emitter := ECS.table_get_component(&s.world.builtin.particle_emitter, entity)
	if transform == nil || emitter == nil do return false

	transform.local.position = {desc.position[0], desc.position[1], desc.position[2]}
	transform.world = mat4_from_trs(transform.local.position, transform.local.rotation, transform.local.scale)
	transform.previous_world = transform.world
	transform.dirty = false
	emitter^ = particle_component_from_desc(desc)
	return true
}

renderer_service_post_settings :: proc(out: ^Core.Renderer_Post_Settings) {
	if out == nil do return
	out^ = post_settings_to_core(BF_GPU_STATE.module.settings.post)
}

renderer_service_atmosphere_settings :: proc(out: ^Core.Atmosphere_Settings) {
	if out == nil do return
	out^ = BF_GPU_STATE.module.atmosphere
}

renderer_service_set_atmosphere_settings :: proc(settings: ^Core.Atmosphere_Settings) {
	if settings == nil do return
	next := settings^
	// Clamp values to ranges the LUT shaders are built for.
	next.rayleigh = clamp(next.rayleigh, 0.0, 4.0)
	next.mie = clamp(next.mie, 0.0, 4.0)
	next.ozone = clamp(next.ozone, 0.0, 4.0)
	next.haze = clamp(next.haze, 0.0, 4.0)
	next.sun_intensity = clamp(next.sun_intensity, 0.0, 32.0)
	for next.time_of_day < 0 do next.time_of_day += 24.0
	for next.time_of_day >= 24 do next.time_of_day -= 24.0
	next.ground_albedo = clamp(next.ground_albedo, 0.0, 1.0)
	next.cloud_time_offset = clamp(next.cloud_time_offset, -3600.0, 3600.0)
	next.wind_speed = clamp(next.wind_speed, 0.0, 120.0)
	for i in 0 ..< 3 {
		layer := &next.cloud_layers[i]
		layer.coverage = clamp(layer.coverage, 0.0, 1.0)
		layer.density = clamp(layer.density, 0.0, 4.0)
		layer.altitude = clamp(layer.altitude, 10.0, 60000.0)
		layer.speed = clamp(layer.speed, 0.0, 16.0)
		layer.scale = clamp(layer.scale, 0.05, 8.0)
	}
	if next.mode != .HDRI && next.mode != .Hybrid && next.mode != .Procedural {
		next.mode = .HDRI
	}
	BF_GPU_STATE.module.atmosphere = next
}

renderer_service_volumetric_fog_settings :: proc(out: ^Core.Volumetric_Fog_Settings) {
	if out == nil do return
	out^ = BF_GPU_STATE.module.volumetric_fog
}

renderer_service_set_volumetric_fog_settings :: proc(settings: ^Core.Volumetric_Fog_Settings) {
	if settings == nil do return
	next := settings^
	next.density_scale = clamp(next.density_scale, 0.0, 16.0)
	next.sun_scatter_scale = clamp(next.sun_scatter_scale, 0.0, 16.0)
	next.filter_strength = clamp(next.filter_strength, 0.0, 4.0)
	next.height_fog_blend = clamp(next.height_fog_blend, 0.0, 1.0)
	BF_GPU_STATE.module.volumetric_fog = next
}

renderer_service_climate_settings :: proc(out: ^Core.Climate_Settings) {
	if out == nil do return
	out^ = BF_GPU_STATE.module.climate
}

renderer_service_set_climate_settings :: proc(settings: ^Core.Climate_Settings) {
	if settings == nil do return
	next := settings^
	if u8(next.biome) >= Core.CLIMATE_BIOME_COUNT do next.biome = .Temperate
	if u8(next.season) >= Core.CLIMATE_SEASON_COUNT do next.season = .Summer
	next.season_phase = clamp(next.season_phase, 0.0, 1.0)
	next.latitude_deg = clamp(next.latitude_deg, -90.0, 90.0)
	next.elevation_m = clamp(next.elevation_m, 0.0, 20000.0)
	next.temp_offset_c = clamp(next.temp_offset_c, -60.0, 60.0)
	next.precip_bias = clamp(next.precip_bias, -1.0, 1.0)
	next.humidity_bias = clamp(next.humidity_bias, -1.0, 1.0)
	next.wind_bias = clamp(next.wind_bias, -1.0, 1.0)
	next.dust_bias = clamp(next.dust_bias, -1.0, 1.0)
	next.snow_line_m = clamp(next.snow_line_m, 0.0, 20000.0)
	BF_GPU_STATE.module.climate = next
}

renderer_service_weather_preview_settings :: proc(out: ^Core.Weather_Preview_Settings) {
	if out == nil do return
	out^ = BF_GPU_STATE.module.weather_preview
}

	renderer_service_weather_state :: proc(out: ^Core.Weather_Runtime_State) {
		if out == nil do return
		s := &BF_GPU_STATE.module
		out.weather = s.weather
		out.surface = s.weather_surface
		out.drift = s.weather_drift
		out.lightning = s.weather_lightning
		out.time = s.frame_ctx.frame_ctx.weather_time
		out.sun_direction = s.resolved_sun_dir
		out.sun_radiance = s.resolved_sun_color
	}

	renderer_service_set_weather_preview_settings :: proc(settings: ^Core.Weather_Preview_Settings) {
	if settings == nil {
		BF_GPU_STATE.module.weather_preview = Core.weather_preview_default()
		return
	}
	next := settings^
	next.overcast = clamp(next.overcast, 0.0, 1.0)
	next.storm = clamp(next.storm, 0.0, 1.0)
	next.wind_speed = max(next.wind_speed, 0.0)
	next.humidity = clamp(next.humidity, 0.0, 1.0)
	next.dust = clamp(next.dust, 0.0, 1.0)
	if u8(next.precip_type) > u8(Core.Precip_Type.Hail) do next.precip_type = .None
	next.precip_intensity = clamp(next.precip_intensity, 0.0, 1.0)
	next.temperature_c = clamp(next.temperature_c, Core.WEATHER_THERMAL_MIN_C, Core.WEATHER_THERMAL_MAX_C)
	next.lightning = clamp(next.lightning, 0.0, 1.0)
	next.wetness = clamp(next.wetness, 0.0, 1.0)
	next.snow_cover = clamp(next.snow_cover, 0.0, 1.0)
	next.dust_cover = clamp(next.dust_cover, 0.0, 1.0)
	next.puddles = clamp(next.puddles, 0.0, 1.0)
	if !(next.weather_time_s >= 0.0) do next.weather_time_s = 0.0
	if next.weather_time_s > 1_000_000.0 do next.weather_time_s = 1_000_000.0
	BF_GPU_STATE.module.weather_preview = next
}

renderer_service_set_post_settings :: proc(settings: ^Core.Renderer_Post_Settings) {
	if settings == nil do return
	prev := BF_GPU_STATE.module.settings.post
	next := post_settings_for_profile(post_settings_sanitize(post_settings_from_core(settings^)))
	next = post_settings_apply_a_b_overrides(next)
	BF_GPU_STATE.module.settings.post = next

	// A sample-count change cannot be applied mid-recording: targets and geometry
	// pipelines bake the count. Flag it so the upload stage rebuilds with GPU drained.
	if anti_aliasing_samples(prev.aa) != anti_aliasing_samples(next.aa) {
		BF_GPU_STATE.module.aa_switch_pending = true
	}
}


vsync_mode_to_core :: #force_inline proc(mode: Vsync_Mode) -> Core.Vsync_Mode {
	switch mode {
	case .Off:     return .Off
	case .Mailbox: return .Mailbox
	case .Fifo:    return .Fifo
	}
	return .Mailbox
}

vsync_mode_from_core :: #force_inline proc(mode: Core.Vsync_Mode) -> Vsync_Mode {
	switch mode {
	case .Off:     return .Off
	case .Mailbox: return .Mailbox
	case .Fifo:    return .Fifo
	}
	return .Mailbox
}

// Builds the SDK view from live renderer settings. Pure.
graphics_settings_from_runtime :: proc(
	rt: GPU_Runtime_Settings,
	light_tiles: bool,
) -> Core.Graphics_Settings {
	return {
		quality_preset          = rt.quality_preset,
		quality_preset_resolved = rt.quality_preset_resolved,
		resolution_scale   = rt.render_scale,
		vsync_mode         = vsync_mode_to_core(rt.vsync),
		frame_limit        = rt.frame_rate_limit,
		aa                 = Core.Anti_Aliasing_Mode(rt.post.aa),
		cmaa2_extra_sharpness = rt.post.cmaa2_extra_sharpness,
		cmaa2_geometry_edges = rt.post.cmaa2_geometry_edges,
		cmaa2_geometry_threshold = rt.post.cmaa2_geometry_threshold,
		cmaa2_edge_threshold = rt.post.cmaa2_edge_threshold,
		upscaling          = .Off,
		lod_bias           = rt.lod_bias,
		lod_count          = rt.lod_count,
		depth_prepass      = rt.depth_prepass,
		specular_antialiasing = rt.specular_antialiasing,
		shadow_pcf_taps    = rt.shadow_pcf_taps,
		static_shadow_cache = rt.static_shadow_cache,
		sun_contact_shadows = rt.sun_contact_shadows,
		shadow_max_distance = rt.shadow_max_distance,
		shadow_light_angular_deg = rt.shadow_light_angular_deg,
		shadow_softness    = rt.shadow_softness,
		shadow_blend_band  = rt.shadow_blend_band,
		particles_enabled  = rt.particles_enabled,
		particle_budget    = rt.particle_budget,
		particle_quality   = rt.particle_quality,
		terrain_quality    = Core.Terrain_Quality(rt.terrain_quality),
		terrain_view_distance_chunks = rt.terrain_view_distance_chunks,
		terrain_view_distance = rt.terrain_view_distance,
		terrain_lod_subdivide = rt.terrain_lod_subdivide,
		terrain_lod_bias      = rt.terrain_lod_bias,
		terrain_chunk_cells   = f32(rt.terrain_chunk_cells),
		ambient_light         = rt.ambient_light,
		gtao_slices        = rt.post.gtao_slices,
		gtao_steps         = rt.post.gtao_steps,
		hiz_occlusion      = rt.hiz_occlusion,
		frustum_culling    = rt.frustum_culling,
		cone_culling       = rt.cone_culling,
		morton_clustering  = rt.morton_clustering,
		light_tiles        = light_tiles,
		async_compute_cull = rt.async_compute_cull,
		descriptor_backend = u32(vulkan_descriptor_backend()),
	}
}

// Folds the SDK view back into GPU_Runtime_Settings, preserving unexposed fields.
graphics_settings_to_runtime :: proc(
	gs: Core.Graphics_Settings,
	base: GPU_Runtime_Settings,
) -> GPU_Runtime_Settings {
	rt := base
	rt.quality_preset      = gs.quality_preset
	rt.render_scale        = gs.resolution_scale
	rt.vsync               = vsync_mode_from_core(gs.vsync_mode)
	rt.frame_rate_limit    = gs.frame_limit
	rt.lod_bias            = gs.lod_bias
	rt.lod_count           = gs.lod_count
	rt.depth_prepass       = gs.depth_prepass
	rt.specular_antialiasing = gs.specular_antialiasing
	rt.shadow_pcf_taps     = gs.shadow_pcf_taps
	rt.static_shadow_cache = gs.static_shadow_cache
	rt.sun_contact_shadows = gs.sun_contact_shadows
	rt.shadow_max_distance = gs.shadow_max_distance
	rt.shadow_light_angular_deg = gs.shadow_light_angular_deg
	rt.shadow_softness     = gs.shadow_softness
	rt.shadow_blend_band   = gs.shadow_blend_band
	rt.hiz_occlusion       = gs.hiz_occlusion
	rt.frustum_culling     = gs.frustum_culling
	rt.cone_culling        = gs.cone_culling
	rt.morton_clustering   = gs.morton_clustering
	rt.async_compute_cull  = gs.async_compute_cull
	rt.particles_enabled   = gs.particles_enabled
	rt.particle_budget     = gs.particle_budget
	rt.particle_quality    = gs.particle_quality
	rt.terrain_quality       = u8(gs.terrain_quality)
	rt.terrain_view_distance_chunks = gs.terrain_view_distance_chunks
	rt.terrain_view_distance = gs.terrain_view_distance
	rt.terrain_lod_subdivide = gs.terrain_lod_subdivide
	rt.terrain_chunk_cells   = u32(max(gs.terrain_chunk_cells, 0))
	rt.terrain_lod_bias      = gs.terrain_lod_bias
	rt.ambient_light         = gs.ambient_light
	// Preserve the per-level post look; only user-facing graphics fields are taken.
	rt.post = base.post
	rt.post.gtao_slices    = gs.gtao_slices
	rt.post.gtao_steps     = gs.gtao_steps
	rt.post.aa             = Anti_Aliasing_Mode(gs.aa)
	rt.post.cmaa2_extra_sharpness = gs.cmaa2_extra_sharpness
	rt.post.cmaa2_geometry_edges = gs.cmaa2_geometry_edges
	rt.post.cmaa2_geometry_threshold = gs.cmaa2_geometry_threshold
	rt.post.cmaa2_edge_threshold = gs.cmaa2_edge_threshold
	return rt
}

renderer_service_graphics_settings :: proc(out: ^Core.Graphics_Settings) {
	if out == nil do return
	out^ = graphics_settings_from_runtime(
		BF_GPU_STATE.module.settings,
		BF_GPU_STATE.module.light_tiles,
	)
}

renderer_service_set_graphics_settings :: proc(settings: ^Core.Graphics_Settings) {
	if settings == nil do return
	s := &BF_GPU_STATE.module

	if settings.upscaling != .Off {
		log.warnf(
			"[BF_GPU] upscaling mode %v is not implemented; staying at native resolution",
			settings.upscaling,
		)
	}

	was_vsync := s.settings.vsync
	updated := graphics_settings_to_runtime(settings^, s.settings)
	// A tier change re-applies the full preset (render scale, AA, shadows, terrain
	// distance, AO budget). Auto on a discrete device preserves authored values.
	if settings.quality_preset != s.settings.quality_preset {
		apply_quality_preset_values(
			&updated,
			settings.quality_preset,
			gpu_low_tier(),
		)
	}
	s.light_tiles = settings.light_tiles
	renderer_apply_settings(updated)

	// Present mode is fixed at swapchain creation, so a vsync change recreates it.
	if was_vsync != s.settings.vsync {
		_ = vulkan_recreate_swapchain()
	}
}

renderer_service_scene_bounds :: proc(min_out, max_out: ^[3]f32) -> bool {
	s := &BF_GPU_STATE.module
	if !s.initialized || !s.scene_bounds_valid do return false
	if min_out != nil do min_out^ = {s.scene_bounds_min.x, s.scene_bounds_min.y, s.scene_bounds_min.z}
	if max_out != nil do max_out^ = {s.scene_bounds_max.x, s.scene_bounds_max.y, s.scene_bounds_max.z}
	return true
}

renderer_service_active_camera_view_proj :: proc(
	out_view_proj: ^[16]f32,
	out_position: ^[3]f32,
) -> bool {
	s := &BF_GPU_STATE.module
	if !s.initialized || s.world == nil do return false

	entity := s.scene.active_camera_entity
	if entity == ECS.ENTITY_INVALID do return false
	transform := ECS.table_get_component(&s.world.builtin.transform, entity)
	camera := ECS.table_get_component(&s.world.builtin.camera, entity)
	if transform == nil || camera == nil do return false

	view := mth.MAT4_IDENTITY
	if inverse, ok := mat4_affine_inverse(transform.world); ok do view = inverse

	aspect := camera.aspect
	if aspect <= 0 do aspect = s.viewport_h > 0 ? s.viewport_w / s.viewport_h : 1.0
	near := camera.near_plane > 0 ? camera.near_plane : 0.1
	far := camera.far_plane > near ? camera.far_plane : near + 1000.0

	projection: mth.Mat4
	switch camera.projection {
	case .Perspective:
		projection = mat4_perspective(camera.fov_y, aspect, near, far)
	case .Orthographic:
		projection = mat4_orthographic(camera.ortho_height, aspect, near, far)
	}

	if out_view_proj != nil do out_view_proj^ = mat4_mul(projection, view)
	if out_position != nil {
		out_position^ = {transform.world[12], transform.world[13], transform.world[14]}
	}
	return true
}

renderer_service_stats :: proc(out: ^Core.Renderer_Stats) {
	if out == nil do return
	s := &BF_GPU_STATE.module
	terrain: Core.Terrain_Stats
	terrain_mesh_stats(&terrain)
	out^ = Core.Renderer_Stats {
		models            = u32(max(len(s.store.models) - 1, 0)),
		meshes            = u32(max(len(s.store.meshes) - 1, 0)),
		materials         = u32(max(len(s.store.materials) - 1, 0)),
		textures          = u32(max(len(s.store.textures) - 1, 0)),
		instances         = u32(len(s.scene.instances)),
		visible_instances = gpu_scene_visible_instance_count(&s.gpu),
		draw_calls        = gpu_scene_draw_call_count(&s.gpu),
		cameras           = s.stats.cameras,
		pending_assets    = s.stats.pending_assets,
		active_camera     = handle_from_entity(s.scene.active_camera_entity),
		main_camera       = handle_from_entity(s.scene.main_camera_entity),
		viewport_w        = s.viewport_w,
		viewport_h        = s.viewport_h,
		terrain           = terrain,
	}
}

renderer_service_set_selection_outline :: proc(entity: u32) {
	state := &VULKAN_TRADITIONAL_STATE
	if entity == INVALID_INDEX {
		state.selection_outline_count = 0
		return
	}
	state.selection_outline_entities[0] = entity
	state.selection_outline_count = 1
}

renderer_service_set_selection_outline_list :: proc(entities: [^]u32, count: u32) {
	state := &VULKAN_TRADITIONAL_STATE
	if entities == nil {
		state.selection_outline_count = 0
		return
	}
	n := count
	if n > TR_OUTLINE_MAX_ENTITIES do n = TR_OUTLINE_MAX_ENTITIES
	for i in 0 ..< int(n) do state.selection_outline_entities[i] = entities[i]
	state.selection_outline_count = n
}

renderer_service_environment_set_source :: proc(path: [^]u8, len: u32) -> bool {
	if len > 0 && path == nil do return false
	return gpu_environment_request_source(string(path[:len]))
}

renderer_service_environment_source :: proc(out: [^]u8, capacity: u32) -> u32 {
	src := string(ENV_RESOLVED_BUFFER[:ENV_RESOLVED_LEN])
	n := min(len(src), int(capacity))
	if n > 0 && out != nil do copy(out[:n], src)
	return u32(n)
}

renderer_service_overlay_lines_set :: proc(
	vertices: [^]Core.Overlay_Line_Vertex,
	count: u32,
) -> bool {
	return overlay_lines_set(vertices, count)
}

renderer_service_overlay_lines_clear :: proc() {
	overlay_lines_clear()
}

renderer_service_overlay_layer_lines_set :: proc(
	layer: u32,
	vertices: [^]Core.Overlay_Line_Vertex,
	count: u32,
) -> bool {
	return overlay_layer_lines_set(layer, vertices, count)
}

renderer_service_overlay_layer_lines_clear :: proc(layer: u32) {
	overlay_layer_lines_clear(layer)
}

renderer_service_overlay_mesh_set :: proc(
	vertices: [^]Core.Overlay_Line_Vertex,
	count: u32,
) -> bool {
	return overlay_mesh_set(vertices, count)
}

renderer_service_overlay_mesh_clear :: proc() {
	overlay_mesh_clear()
}

renderer_service_terrain_mesh_set :: proc(desc: ^Core.Terrain_Mesh_Desc) -> bool {
	return terrain_mesh_set(desc)
}

renderer_service_terrain_mesh_set_at :: proc(index: u32, desc: ^Core.Terrain_Mesh_Desc) -> bool {
	return terrain_mesh_set_at(int(index), desc)
}

renderer_service_terrain_mesh_clear_at :: proc(index: u32) {
	terrain_mesh_clear_at(int(index))
}

renderer_service_terrain_mesh_clear :: proc() {
	terrain_mesh_clear()
}

renderer_service_terrain_decals_configure :: proc(
	origin_x, origin_z, span: f32,
	resolution: u32,
) -> bool {
	return terrain_decals_configure(origin_x, origin_z, span, resolution)
}

renderer_service_terrain_decal_stamp :: proc(
	world_x, world_z, radius, normal_x, normal_z, depth, strength: f32,
) -> bool {
	return terrain_decal_stamp(world_x, world_z, radius, normal_x, normal_z, depth, strength)
}

renderer_service_terrain_decal_stamp_shaped :: proc(
	world_x, world_z, radius, normal_x, normal_z, depth, strength, shoulder: f32,
) -> bool {
	return terrain_decal_stamp_shaped(
		world_x, world_z, radius, normal_x, normal_z, depth, strength, shoulder,
	)
}

renderer_service_terrain_decals_clear :: proc() {
	terrain_decals_clear()
}

renderer_service_terrain_decals_configure_at :: proc(
	index: u32,
	origin_x, origin_z, span: f32,
	resolution: u32,
) -> bool {
	return terrain_decals_configure_at(int(index), origin_x, origin_z, span, resolution)
}

renderer_service_terrain_decal_stamp_shaped_at :: proc(
	index: u32,
	world_x, world_z, radius, normal_x, normal_z, depth, strength, shoulder: f32,
) -> bool {
	return terrain_decal_stamp_shaped_at(
		int(index), world_x, world_z, radius, normal_x, normal_z, depth, strength, shoulder,
	)
}

renderer_service_terrain_decal_stamp_textured_at :: proc(
	index: u32,
	world_x, world_z, radius, rotation, normal_x, normal_z, depth, strength, shoulder: f32,
	texture_index: u32,
) -> bool {
	return terrain_decal_stamp_textured_at(
		int(index), world_x, world_z, radius, rotation, normal_x, normal_z, depth, strength,
		shoulder, texture_index,
	)
}

renderer_service_terrain_decals_clear_at :: proc(index: u32) {
	terrain_decals_clear_at(int(index))
}

renderer_service_terrain_splat_set :: proc(
	origin_x, origin_z, span: f32,
	width, height: u32,
	texels: [^]u8,
	texel_count: u32,
	active_layer, layer_count: u32,
) -> bool {
	return terrain_splat_set(
		origin_x, origin_z, span, width, height,
		texels, texel_count, active_layer, layer_count,
	)
}

renderer_service_terrain_splat_clear :: proc() {
	terrain_splat_clear()
}

renderer_service_overlay_layer_mesh_set :: proc(
	layer: u32,
	vertices: [^]Core.Overlay_Line_Vertex,
	count: u32,
) -> bool {
	return overlay_layer_mesh_set(layer, vertices, count)
}

renderer_service_overlay_layer_mesh_clear :: proc(layer: u32) {
	overlay_layer_mesh_clear(layer)
}

renderer_service_overlay_preview_textures_set :: proc(
	textures: [^]Core.Overlay_Preview_Texture,
	count: u32,
) -> bool {
	return overlay_preview_textures_set(textures, count)
}

renderer_service_overlay_layer_preview_mesh_set :: proc(
	layer: u32,
	vertices: [^]Core.Overlay_Preview_Vertex,
	count: u32,
) -> bool {
	return overlay_layer_preview_mesh_set(layer, vertices, count)
}

renderer_service_overlay_layer_preview_mesh_clear :: proc(layer: u32) {
	overlay_layer_preview_mesh_clear(layer)
}

renderer_service_set_preview_mode :: proc(active: bool) {
	renderer_set_preview_mode(active)
}

renderer_service_set_scene_clip :: proc(rect: [4]f32) {
	set_scene_clip(rect)
}

renderer_service_set_view_panes :: proc(panes: [^]Core.Renderer_View_Pane, count: u32) {
	set_view_panes(panes, count)
}

renderer_service_set_viewport_visible :: proc(visible: bool) {
	set_scene_visible(visible)
}

renderer_service_active_world :: proc() -> rawptr {
	s := &BF_GPU_STATE.module
	if !s.initialized do return nil
	return rawptr(s.world)
}

renderer_service_set_world :: proc(world: rawptr) -> bool {
	s := &BF_GPU_STATE.module
	if !s.initialized || world == nil do return false
	next := cast(^ECS.World)world
	if s.world == next do return true

	gpu_scene_reset_world_switch(&s.gpu, &s.scene)
	extraction_plan_invalidate_cache(&s.extract_plan)
	s.world = next
	s.source.world = next
	s.source.bindings = {}
	s.source.scope = .Visible_Chunks
	s.source.entities = nil
	s.source.main_camera = ECS.ENTITY_INVALID
	s.source.active_camera = ECS.ENTITY_INVALID
	clear(&s.cameras)
	clear(&s.lights)
	clear(&s.particles)
	s.extract_active = false
	s.scene_bounds_valid = false
	if !extraction_bindings_resolve(&s.source.bindings, s.world) {
		log.warn("[BF_GPU] set_world: extraction bindings did not resolve for the new world")
	}
	return true
}

renderer_service_set_terrain_material :: proc(
	base_color: [3]f32,
	grid_spacing: f32,
	grid_strength: f32,
) {
	set_terrain_material(base_color, grid_spacing, grid_strength)
}

renderer_service_set_terrain_shader_source :: proc(source: [^]u8, len: u32) -> bool {
	if source == nil || len == 0 do return false
	return terrain_set_generated_source(string(source[:len]))
}

renderer_service_set_terrain_depth_shader_source :: proc(source: [^]u8, len: u32) -> bool {
	if source == nil || len == 0 do return false
	return terrain_set_generated_depth_source(string(source[:len]))
}

renderer_service_terrain_use_prototype :: proc() {
	terrain_use_prototype()
}

// Resolves a texture source via the shared asset DB and GPU store, queueing it
// when not yet resident so the caller can retry after the loader catches up.
renderer_service_texture_bindless_index :: proc(
	path: [^]u8,
	len: u32,
	out_index: ^u32,
) -> bool {
	if path == nil || len == 0 || out_index == nil do return false
	db := BF_GPU_STATE.module.asset_db
	if !Core.asset_db_is_valid(db) do return false

	source := string(path[:len])
	asset := Core.asset_find(db, .Texture, source)
	if asset == Core.ASSET_INVALID {
		asset = Core.asset_intern(db, .Texture, source)
		if asset == Core.ASSET_INVALID do return false
	}

	// Terrain material textures are not referenced by a GPU material, so pin them
	// or the residency scan evicts them.
	asset_loader_pin_texture(&BF_GPU_STATE.module.asset_loader, asset)
	_ = Core.asset_request(db, asset)

	store := renderer_resource_store()
	id := gpu_texture_find(store, asset)
	texture := gpu_texture_get(store, id)
	if texture == nil || texture.bindless_index == 0 {
		// A record can claim Ready after its GPU copy was evicted; requeue it.
		if record := Core.asset_get(db, asset); record != nil && record.state == .Ready {
			_ = Core.asset_mark_unloaded(db, asset)
			_ = Core.asset_request(db, asset)
		}
		return false
	}

	out_index^ = texture.bindless_index
	return true
}

// Returns the final path component of an asset source, accepting both separators.
@(private)
model_source_basename :: proc(source: string) -> string {
	for i := len(source) - 1; i >= 0; i -= 1 {
		if source[i] == '/' || source[i] == '\\' do return source[i + 1:]
	}
	return source
}

// Finds the interned model record for `source`: exact normalized match first,
// then a unique basename match. Ambiguous matches fail.
@(private)
renderer_resolve_model_asset :: proc(db: ^Core.Asset_DB, source: string) -> Core.Asset_ID {
	asset := Core.asset_find(db, .Model, source)
	if asset != Core.ASSET_INVALID do return asset

	base := model_source_basename(source)
	if len(base) == 0 do return Core.ASSET_INVALID
	found := Core.ASSET_INVALID
	for &record in db.records {
		if record.type != .Model do continue
		if model_source_basename(record.source) != base do continue
		if found != Core.ASSET_INVALID && found != record.id do return Core.ASSET_INVALID
		found = record.id
	}
	return found
}

// Stores a per-model LOD/cull profile resolved through the asset DB, covering
// every instance of the asset. Folded in on the next upload.
renderer_service_set_asset_lod :: proc(
	path: [^]u8,
	len: u32,
	settings: ^Core.Asset_LOD_Settings,
) -> bool {
	if path == nil || len == 0 || settings == nil do return false
	db := BF_GPU_STATE.module.asset_db
	if !Core.asset_db_is_valid(db) do return false

	source := string(path[:len])
	asset := renderer_resolve_model_asset(db, source)
	if asset == Core.ASSET_INVALID {
		asset = Core.asset_intern(db, .Model, source)
		if asset == Core.ASSET_INVALID do return false
	}
	set_asset_lod_settings(asset, settings^)
	return true
}

// Binds a billboard/imposter proxy texture to a model's LOD profile; zero-length
// path clears it. The texture is pinned so the residency scan cannot evict it.
renderer_service_set_asset_lod_texture :: proc(
	model_path: [^]u8,
	model_len: u32,
	kind: Core.Asset_LOD_Texture_Kind,
	texture_path: [^]u8,
	texture_len: u32,
) -> bool {
	if model_path == nil || model_len == 0 do return false
	db := BF_GPU_STATE.module.asset_db
	if !Core.asset_db_is_valid(db) do return false

	model_source := string(model_path[:model_len])
	model_asset := renderer_resolve_model_asset(db, model_source)
	if model_asset == Core.ASSET_INVALID {
		model_asset = Core.asset_intern(db, .Model, model_source)
		if model_asset == Core.ASSET_INVALID do return false
	}

	if texture_path == nil || texture_len == 0 {
		set_asset_lod_texture_settings(model_asset, kind, Core.ASSET_INVALID)
		return true
	}

	tex_source := string(texture_path[:texture_len])
	tex_asset := Core.asset_find(db, .Texture, tex_source)
	if tex_asset == Core.ASSET_INVALID {
		tex_asset = Core.asset_intern(db, .Texture, tex_source)
		if tex_asset == Core.ASSET_INVALID do return false
	}
	asset_loader_pin_texture(&BF_GPU_STATE.module.asset_loader, tex_asset)
	_ = Core.asset_request(db, tex_asset)
	set_asset_lod_texture_settings(model_asset, kind, tex_asset)
	return true
}

// Finds the interned material container record for `source`: exact normalized
// match first, then a unique basename match. Ambiguous matches fail.
@(private)
renderer_resolve_material_asset :: proc(db: ^Core.Asset_DB, source: string) -> Core.Asset_ID {
	asset := Core.asset_find(db, .Material, source)
	if asset != Core.ASSET_INVALID do return asset

	base := model_source_basename(source)
	if len(base) == 0 do return Core.ASSET_INVALID
	found := Core.ASSET_INVALID
	for &record in db.records {
		if record.type != .Material do continue
		if model_source_basename(record.source) != base do continue
		if found != Core.ASSET_INVALID && found != record.id do return Core.ASSET_INVALID
		found = record.id
	}
	return found
}

// Re-reads a material container on the render thread and updates its slots in
// place so a material graph rebake reaches existing mesh instances.
renderer_service_reload_material :: proc(path: [^]u8, len: u32) -> bool {
	if path == nil || len == 0 do return false
	db := BF_GPU_STATE.module.asset_db
	if !Core.asset_db_is_valid(db) do return false

	source := string(path[:len])
	asset := renderer_resolve_material_asset(db, source)
	if asset == Core.ASSET_INVALID {
		// A brand-new container may not have been interned yet; request it so the
		// loader registers it normally.
		if !Core.asset_source_is_safe(source) do return false
		asset = Core.asset_intern(db, .Material, source)
		if asset == Core.ASSET_INVALID do return false
		_ = Core.asset_request(db, asset)
		return true
	}
	asset_loader_request_reload(&BF_GPU_STATE.module.asset_loader, asset)
	return true
}

// Evicts a cooked model's GPU payload and requeues it so a re-cook is picked up
// without restart. The eviction runs on the render thread.
renderer_service_reload_asset :: proc(path: [^]u8, len: u32) -> bool {
	if path == nil || len == 0 do return false
	db := BF_GPU_STATE.module.asset_db
	if !Core.asset_db_is_valid(db) do return false

	// Resolve only: interning here would create a record that never loads.
	asset := renderer_resolve_model_asset(db, string(path[:len]))
	if asset == Core.ASSET_INVALID do return false
	asset_loader_request_reload(&BF_GPU_STATE.module.asset_loader, asset)
	return true
}

// Reports how many LOD levels the model baked (reads the thread-safe table).
renderer_service_model_lod_levels :: proc(path: [^]u8, len: u32) -> u32 {
	if path == nil || len == 0 do return 0
	db := BF_GPU_STATE.module.asset_db
	if !Core.asset_db_is_valid(db) do return 0
	asset := renderer_resolve_model_asset(db, string(path[:len]))
	if asset == Core.ASSET_INVALID do return 0
	return asset_lod_get_levels(asset)
}

new_renderer_service :: proc(allocator := context.allocator) -> ^Core.Renderer_Service_ABI {
	svc := new(Core.Renderer_Service_ABI, allocator)
	svc.camera_create     = renderer_service_camera_create
	svc.camera_destroy    = renderer_service_camera_destroy
	svc.camera_update     = renderer_service_camera_update
	svc.camera_set_active = renderer_service_camera_set_active
	svc.camera_set_main   = renderer_service_camera_set_main
	svc.light_create      = renderer_service_light_create
	svc.light_destroy     = renderer_service_light_destroy
	svc.light_update      = renderer_service_light_update
	svc.particle_create   = renderer_service_particle_create
	svc.particle_destroy  = renderer_service_particle_destroy
	svc.particle_update   = renderer_service_particle_update
	svc.set_viewport      = renderer_service_set_viewport
	svc.scene_bounds      = renderer_service_scene_bounds
	svc.stats             = renderer_service_stats
	svc.debug_settings    = renderer_debug_settings
	svc.set_debug_view    = renderer_set_debug_view
	svc.get_debug_view    = renderer_get_debug_view
	svc.post_settings      = renderer_service_post_settings
	svc.set_post_settings  = renderer_service_set_post_settings
	svc.atmosphere_settings = renderer_service_atmosphere_settings
	svc.set_atmosphere_settings = renderer_service_set_atmosphere_settings
	svc.volumetric_fog_settings = renderer_service_volumetric_fog_settings
	svc.set_volumetric_fog_settings = renderer_service_set_volumetric_fog_settings
	svc.climate_settings = renderer_service_climate_settings
	svc.set_climate_settings = renderer_service_set_climate_settings
	svc.weather_preview_settings = renderer_service_weather_preview_settings
	svc.set_weather_preview_settings = renderer_service_set_weather_preview_settings
	svc.weather_state = renderer_service_weather_state
	svc.set_debug_settings = renderer_set_debug_settings
	svc.graphics_settings     = renderer_service_graphics_settings
	svc.set_graphics_settings = renderer_service_set_graphics_settings
	svc.active_camera_view_proj = renderer_service_active_camera_view_proj
	svc.set_selection_outline = renderer_service_set_selection_outline
	svc.set_selection_outline_list = renderer_service_set_selection_outline_list
	svc.environment_set_source = renderer_service_environment_set_source
	svc.environment_source     = renderer_service_environment_source
	svc.overlay_lines_set   = renderer_service_overlay_lines_set
	svc.overlay_lines_clear = renderer_service_overlay_lines_clear
	svc.overlay_layer_lines_set   = renderer_service_overlay_layer_lines_set
	svc.overlay_layer_lines_clear = renderer_service_overlay_layer_lines_clear
	svc.overlay_mesh_set    = renderer_service_overlay_mesh_set
	svc.overlay_mesh_clear  = renderer_service_overlay_mesh_clear
	svc.overlay_layer_mesh_set   = renderer_service_overlay_layer_mesh_set
	svc.overlay_layer_mesh_clear = renderer_service_overlay_layer_mesh_clear
	svc.overlay_preview_textures_set    = renderer_service_overlay_preview_textures_set
	svc.overlay_layer_preview_mesh_set  = renderer_service_overlay_layer_preview_mesh_set
	svc.overlay_layer_preview_mesh_clear = renderer_service_overlay_layer_preview_mesh_clear
	svc.set_preview_mode         = renderer_service_set_preview_mode
	svc.terrain_mesh_set         = renderer_service_terrain_mesh_set
	svc.terrain_mesh_clear       = renderer_service_terrain_mesh_clear
	svc.terrain_mesh_set_at      = renderer_service_terrain_mesh_set_at
	svc.terrain_mesh_clear_at    = renderer_service_terrain_mesh_clear_at
	svc.terrain_decals_configure = renderer_service_terrain_decals_configure
	svc.terrain_decal_stamp      = renderer_service_terrain_decal_stamp
	svc.terrain_decal_stamp_shaped = renderer_service_terrain_decal_stamp_shaped
	svc.terrain_decals_clear     = renderer_service_terrain_decals_clear
	svc.terrain_decals_configure_at = renderer_service_terrain_decals_configure_at
	svc.terrain_decal_stamp_shaped_at = renderer_service_terrain_decal_stamp_shaped_at
	svc.terrain_decal_stamp_textured_at = renderer_service_terrain_decal_stamp_textured_at
	svc.terrain_decals_clear_at = renderer_service_terrain_decals_clear_at
	svc.terrain_splat_set        = renderer_service_terrain_splat_set
	svc.terrain_splat_clear      = renderer_service_terrain_splat_clear
	svc.set_culling_debug_frozen = renderer_set_culling_debug_frozen
	svc.get_culling_debug_frozen = renderer_get_culling_debug_frozen
	svc.set_scene_clip      = renderer_service_set_scene_clip
	svc.set_view_panes      = renderer_service_set_view_panes
	svc.set_viewport_visible = renderer_service_set_viewport_visible
	svc.set_world           = renderer_service_set_world
	svc.active_world        = renderer_service_active_world
	svc.set_terrain_material = renderer_service_set_terrain_material
	svc.set_terrain_shader_source = renderer_service_set_terrain_shader_source
	svc.set_terrain_depth_shader_source = renderer_service_set_terrain_depth_shader_source
	svc.terrain_use_prototype = renderer_service_terrain_use_prototype
	svc.texture_bindless_index = renderer_service_texture_bindless_index
	svc.set_asset_lod       = renderer_service_set_asset_lod
	svc.set_asset_lod_texture = renderer_service_set_asset_lod_texture
	svc.reload_asset       = renderer_service_reload_asset
	svc.reload_material    = renderer_service_reload_material
	svc.model_lod_levels   = renderer_service_model_lod_levels
	svc.socket_world_transform     = renderer_service_socket_world_transform
	svc.set_entity_world_transform = renderer_service_set_entity_world_transform
	svc.instance           = cast(rawptr)svc
	return svc
}

destroy_renderer_service :: proc(instance: rawptr) {
	if instance == nil do return
	free(cast(^Core.Renderer_Service_ABI)instance, context.allocator)
}
